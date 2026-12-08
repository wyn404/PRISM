
import argparse
import datetime
import os

import lightning as L
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from einops import rearrange
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint, TQDMProgressBar
from timm.models.layers import DropPath
from timm.models.layers import trunc_normal_
from torchmetrics.regression import MeanSquaredError, MeanAbsoluteError

from data_factory import data_provider
from utils import save_copy_of_files, random_masking_3D, str2bool


class BASB(nn.Module):
    def __init__(self, dim, ratio=0.5):
        super().__init__()
        # Bottleneck_Adaptive_Spectral_Block
        self.dim = dim
        self.ratio = ratio

        self.low_freq_weight = nn.Parameter(torch.randn(dim, 2, dtype=torch.float32) * 0.02)
        self.global_scale = nn.Parameter(torch.ones(dim))
        self.threshold = nn.Parameter(torch.tensor([0.1]))

    def forward(self, x_in):
        B, N, C = x_in.shape
        # print("BASB x_in.shape", x_in.shape)
        x_fft = torch.fft.rfft(x_in.to(torch.float32), dim=1, norm='ortho')
        F_len = x_fft.shape[1]
        low_cut = max(1, int(F_len * self.ratio))

        mag = torch.abs(x_fft)
        mag_std = mag.std(dim=1, keepdim=True) + 1e-6
        norm_mag = mag / mag_std

        mask = (torch.sigmoid(norm_mag - self.threshold) > 0.5).float()

        weight_low = torch.view_as_complex(self.low_freq_weight).unsqueeze(0) # (1, C)
        x_low = x_fft[:, :low_cut, :] * weight_low * mask[:, :low_cut, :]

        x_high = x_fft[:, low_cut:, :] * self.global_scale.view(1, 1, -1) * 0.1

        x_weighted = torch.cat([x_low, x_high], dim=1)

        # IFFT
        x = torch.fft.irfft(x_weighted, n=N, dim=1, norm='ortho')
        return x.to(x_in.dtype)


class APMB(L.LightningModule):
    def __init__(self, in_features, drop=0.5, split_ratio=0.1, shuffle_groups=2):
        super().__init__()
        # Asymmetric Partial-Mixing Block
        self.split_c = int(in_features * split_ratio)
        self.untouched_c = in_features - self.split_c
        self.groups = shuffle_groups

        self.partial_conv = nn.Conv1d(self.split_c, self.split_c, 3, padding=1, groups=self.split_c)
        self.pointwise = nn.Conv1d(in_features, in_features, 1)

        self.norm = nn.LayerNorm(in_features)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)

    def channel_shuffle(self, x, groups):
        batchsize, num_channels, length = x.data.size()
        channels_per_group = num_channels // groups
        x = x.view(batchsize, groups, channels_per_group, length)
        x = torch.transpose(x, 1, 2).contiguous()
        x = x.view(batchsize, -1, length)
        return x

    def forward(self, x):
        # x: [B, L, C]
        # print("APMB x.shape", x.shape)
        shortcut = x
        x = x.transpose(1, 2) # [B, C, L]
        x_p = x[:, :self.split_c, :]
        x_u = x[:, self.split_c:, :]
        # 2. Partial Evolution
        x_p = self.partial_conv(x_p)
        x = torch.cat([x_p, x_u], dim=1)
        x = self.channel_shuffle(x, self.groups)
        x = self.act(self.pointwise(x))
        x = x.transpose(1, 2)
        x = self.norm(x)
        return shortcut + self.drop(x)


class PRISM_layer(L.LightningModule):
    def __init__(self, dim, mlp_ratio=3., drop=0., drop_path=0., norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.basb = BASB(dim, ratio=args.basb_ratio)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.apmb = APMB(in_features=dim, drop=drop, split_ratio=args.apmb_ratio, shuffle_groups=args.groups)

    def forward(self, x):
        if args.APMB and args.BASB:
            x = x + self.drop_path(self.apmb(self.norm2(self.basb(self.norm1(x)))))
        elif args.APMB:
            x = x + self.drop_path(self.apmb(self.norm2(x)))
        elif args.BASB:
            x = x + self.drop_path(self.basb(self.norm1(x)))
        return x


class PRISM(nn.Module):

    def __init__(self):
        super(PRISM, self).__init__()

        self.patch_size = args.patch_size
        self.stride = self.patch_size // 2
        num_patches = int((args.seq_len - self.patch_size) / self.stride + 1)

        # Layers/Networks
        self.input_layer = nn.Linear(self.patch_size, args.emb_dim)

        dpr = [x.item() for x in torch.linspace(0, args.dropout, args.depth)]  # stochastic depth decay rule

        self.tsla_blocks = nn.ModuleList([
            PRISM_layer(dim=args.emb_dim, drop=args.dropout, drop_path=dpr[i])
            for i in range(args.depth)]
        )

        # Parameters/Embeddings
        self.out_layer = nn.Linear(args.emb_dim * num_patches, args.pred_len)

    def forward(self, x):
        B, L, M = x.shape

        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x /= stdev

        x = rearrange(x, 'b l m -> b m l')
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        x = rearrange(x, 'b m n p -> (b m) n p')
        x = self.input_layer(x)

        for tsla_blk in self.tsla_blocks:
            x = tsla_blk(x)

        outputs = self.out_layer(x.reshape(B * M, -1))
        outputs = rearrange(outputs, '(b m) l -> b l m', b=B)

        outputs = outputs * stdev
        outputs = outputs + means

        return outputs


class model_training(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters()
        self.model = PRISM()
        self.criterion = nn.MSELoss()
        self.mse = MeanSquaredError()
        self.mae = MeanAbsoluteError()
        self.preds = []
        self.trues = []

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = {
            'scheduler': optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2,
                                                              verbose=True),
            'monitor': 'val_mse',
            'interval': 'epoch',
            'frequency': 1
        }
        return {'optimizer': optimizer, 'lr_scheduler': scheduler}

    def _calculate_loss(self, batch, mode="train"):
        batch_x, batch_y, _, _ = batch
        batch_x = batch_x.float().to(device)
        batch_y = batch_y.float().to(device)

        outputs = self.model(batch_x)
        outputs = outputs[:, -args.pred_len:, :]
        batch_y = batch_y[:, -args.pred_len:, :].to(device)
        loss = self.criterion(outputs, batch_y)

        pred = outputs.detach().cpu()
        true = batch_y.detach().cpu()

        mse = self.mse(pred.contiguous(), true.contiguous())
        mae = self.mae(pred.contiguous(), true.contiguous())

        # Logging for both step and epoch
        self.log(f"{mode}_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log(f"{mode}_mse", mse, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log(f"{mode}_mae", mae, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss, pred, true

    def training_step(self, batch, batch_idx):
        loss, _, _ = self._calculate_loss(batch, mode="train")
        return loss

    def validation_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="val")

    def test_step(self, batch, batch_idx):
        loss, preds, trues = self._calculate_loss(batch, mode="test")
        self.preds.append(preds)
        self.trues.append(trues)
        return {'test_loss': loss, 'pred': preds, 'true': trues}

    def on_train_batch_end(self, outputs, batch, batch_idx):
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=4.0)

    def on_test_epoch_end(self):
        preds = torch.cat(self.preds)
        trues = torch.cat(self.trues)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        mse = self.mse(preds.contiguous(), trues.contiguous())
        mae = self.mae(preds, trues)
        print(f"{mae, mse}")


def train_model():
    trainer = L.Trainer(
        default_root_dir=CHECKPOINT_PATH,
        accelerator="auto",
        num_sanity_val_steps=0,
        devices=1,
        max_epochs=args.train_epochs,
        callbacks=[
            checkpoint_callback,
            LearningRateMonitor("epoch"),
            TQDMProgressBar(refresh_rate=500)
        ],
    )
    trainer.logger._log_graph = False  # If True, we plot the computation graph in tensorboard
    trainer.logger._default_hp_metric = None  # Optional logging argument that we don't need

    L.seed_everything(args.seed)  # To be reproducible
    model = model_training()
    trainer.fit(model, train_loader, val_loader)

    # Load the best checkpoint after training
    model = model_training.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
    # Test best model on validation and test set
    val_result = trainer.test(model, dataloaders=val_loader, verbose=False)
    test_result = trainer.test(model, dataloaders=test_loader, verbose=False)
    mse_result = {"test": test_result[0]["test_mse"], "val": val_result[0]["test_mse"]}
    mae_result = {"test": test_result[0]["test_mae"], "val": val_result[0]["test_mae"]}

    return model, mse_result, mae_result


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    # Data args...
    parser.add_argument('--data', type=str, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='data/ETT-small',
                        help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')

    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')

    # forecasting lengths
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')

    # optimization
    parser.add_argument('--train_epochs', type=int, default=30, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='batch size of train input data')
    parser.add_argument('--seed', type=int, default=42)

    # model
    parser.add_argument('--emb_dim', type=int, default=64, help='dimension of model')
    parser.add_argument('--depth', type=int, default=3, help='num of layers')
    parser.add_argument('--dropout', type=float, default=0.5, help='dropout value')
    parser.add_argument('--patch_size', type=int, default=64, help='size of patches')
    parser.add_argument('--basb_ratio', type=float, default=0.5, help='BASB ratio')
    parser.add_argument('--apmb_ratio', type=float, default=0.2, help='APMB ratio')
    parser.add_argument('--groups', type=int, default=4, help='Shuffle groups')

    parser.add_argument('--APMB', type=str2bool, default=True)
    parser.add_argument('--BASB', type=str2bool, default=True)

    args = parser.parse_args()

    device = torch.device('cuda:{}'.format(0))

    # load from checkpoint
    run_description = f"{args.data_path.split('.')[0]}_emb{args.emb_dim}_d{args.depth}_ps{args.patch_size}_"
    run_description += f"{datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S_')}"
    run_description += f"_pl{args.pred_len}_bs{args.batch_size}_"
    run_description += f"_BASB_{args.BASB}_APMB_{args.APMB}"
    run_description += f"__basb_ratio_{args.basb_ratio}_apmb_ratio_{args.apmb_ratio}_drop_{args.dropout}"
    # run_description += f"_{datetime.datetime.now().strftime('%H_%M')}"
    print(f"========== {run_description} ===========")

    CHECKPOINT_PATH = f"logs/{run_description}"
    checkpoint_callback = ModelCheckpoint(
        dirpath=CHECKPOINT_PATH,
        save_top_k=1,
        monitor='val_mse',
        mode='min'
    )

    # Save a copy of this file and configs file as a backup
    save_copy_of_files(checkpoint_callback)

    # Ensure that all operations are deterministic on GPU (if used) for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # load datasets ...
    train_data, train_loader = data_provider(args, flag='train')
    vali_data, val_loader = data_provider(args, flag='val')
    test_data, test_loader = data_provider(args, flag='test')
    print("Dataset loaded ...")

    model, mse_result, mae_result = train_model()
    print("MSE results", mse_result)
    print("MAE  results", mae_result)

    # Save results into an Excel sheet ...
    df = pd.DataFrame({
        'MSE': mse_result,
        'MAE': mae_result
    })
    df.to_excel(os.path.join(CHECKPOINT_PATH, f"results_{datetime.datetime.now().strftime('%H_%M')}.xlsx"))

    # Append results into a text file ...
    os.makedirs("textOutput", exist_ok=True)
    f = open(f"textOutput/{os.path.basename(args.data_path)}.txt", 'a')
    f.write(run_description + "  \n")
    f.write('MSE:{}, MAE:{}'.format(mse_result, mae_result))
    f.write('\n')
    f.write('\n')
    f.close()
