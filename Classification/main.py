import argparse
import datetime
import os
import time

import lightning as L
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint, TQDMProgressBar

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from timm.loss import LabelSmoothingCrossEntropy
from timm.models.layers import DropPath
from timm.models.layers import trunc_normal_
from torchmetrics.classification import MulticlassF1Score
import warnings

from dataloader import *
from thop import profile, clever_format
from utils import get_clf_report, save_copy_of_files, str2bool, random_masking_3D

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
    def __init__(self, in_features, drop=0.1, split_ratio=0.25):
        super().__init__()
        # Asymmetric Partial-Mixing Block
        self.split_c = int(in_features * split_ratio)
        self.untouched_c = in_features - self.split_c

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
        shortcut = x
        x = x.transpose(1, 2) # [B, C, L]

        x_p = x[:, :self.split_c, :]
        x_u = x[:, self.split_c:, :]
        x_p = self.partial_conv(x_p)
        x = torch.cat([x_p, x_u], dim=1)
        x = self.channel_shuffle(x, groups=4)
        x = self.act(self.pointwise(x))
        x = x.transpose(1, 2)
        x = self.norm(x)
        return shortcut + self.drop(x)


class PatchEmbed(L.LightningModule):
    def __init__(self, seq_len, patch_size=8, in_chans=3, embed_dim=384):
        super().__init__()
        stride = patch_size // 2
        num_patches = int((seq_len - patch_size) / stride + 1)
        self.num_patches = num_patches
        self.proj = nn.Conv1d(in_chans, embed_dim, kernel_size=patch_size, stride=stride)

    def forward(self, x):
        x_out = self.proj(x).flatten(2).transpose(1, 2)
        return x_out


class PRISM_layer(L.LightningModule):
    def __init__(self, dim, mlp_ratio=3., drop=0., drop_path=0., norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        # self.basb = BASB(dim)
        self.basb = BASB(dim, ratio=args.BASB_ratio)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.apmb = APMB(in_features=dim, drop=drop, split_ratio=args.APMB_ratio)

    def forward(self, x):
        if args.APMB and args.BASB:
            x = x + self.drop_path(self.apmb(self.norm2(self.basb(self.norm1(x)))))
        elif args.APMB:
            x = x + self.drop_path(self.apmb(self.norm2(x)))
        elif args.BASB:
            x = x + self.drop_path(self.basb(self.norm1(x)))
        return x


class PRISM(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed(
            seq_len=args.seq_len, patch_size=args.patch_size,
            in_chans=args.num_channels, embed_dim=args.emb_dim
        )
        num_patches = self.patch_embed.num_patches

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, args.emb_dim), requires_grad=True)
        self.pos_drop = nn.Dropout(p=args.dropout_rate)

        self.input_layer = nn.Linear(args.patch_size, args.emb_dim)

        dpr = [x.item() for x in torch.linspace(0, args.dropout_rate, args.depth)]  # stochastic depth decay rule

        self.prism_blocks = nn.ModuleList([
            PRISM_layer(dim=args.emb_dim, drop=args.dropout_rate, drop_path=dpr[i])
            for i in range(args.depth)]
        )

        # Classifier head
        self.head = nn.Linear(args.emb_dim, args.num_classes)

        # init weights
        trunc_normal_(self.pos_embed, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


    def pretrain(self, x_in):
        x = self.patch_embed(x_in)
        x = x + self.pos_embed
        x_patched = self.pos_drop(x)

        x_masked, _, self.mask, _ = random_masking_3D(x, mask_ratio=args.masking_ratio)
        self.mask = self.mask.bool()  # mask: [bs x num_patch x n_vars]

        for prism_blk in self.prism_blocks:
            x_masked = prism_blk(x_masked)

        return x_masked, x_patched

    def forward(self, x):
        # print("x.shape", x.shape)
        x = self.patch_embed(x)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for prism_blk in self.prism_blocks:
            x = prism_blk(x)

        x = x.mean(1)
        x = self.head(x)
        return x


class model_pretraining(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters()
        self.model = PRISM()

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=args.pretrain_lr, weight_decay=1e-4)
        return optimizer

    def _calculate_loss(self, batch, mode="train"):
        data = batch[0]

        preds, target = self.model.pretrain(data)

        loss = (preds - target) ** 2
        loss = loss.mean(dim=-1)
        loss = (loss * self.model.mask).sum() / self.model.mask.sum()

        # Logging for both step and epoch
        self.log(f"{mode}_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def training_step(self, batch, batch_idx):
        loss = self._calculate_loss(batch, mode="train")
        return loss

    def validation_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="val")

    def test_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="test")


class model_training(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.save_hyperparameters()
        self.model = PRISM()
        self.f1 = MulticlassF1Score(num_classes=args.num_classes)
        self.criterion = LabelSmoothingCrossEntropy()

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=args.train_lr, weight_decay=1e-4)
        return optimizer

    def _calculate_loss(self, batch, mode="train"):
        data = batch[0]
        labels = batch[1].to(torch.int64)

        preds = self.model.forward(data)
        loss = self.criterion(preds, labels)
        acc = (preds.argmax(dim=-1) == labels).float().mean()
        f1 = self.f1(preds, labels)

        # Logging for both step and epoch
        self.log(f"{mode}_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log(f"{mode}_acc", acc, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log(f"{mode}_f1", f1, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def training_step(self, batch, batch_idx):
        loss = self._calculate_loss(batch, mode="train")
        return loss

    def validation_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="val")

    def test_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="test")



def pretrain_model():
    PRETRAIN_MAX_EPOCHS = args.pretrain_epochs

    trainer = L.Trainer(
        default_root_dir=CHECKPOINT_PATH,
        accelerator="auto",
        devices=1,
        num_sanity_val_steps=0,
        max_epochs=PRETRAIN_MAX_EPOCHS,
        callbacks=[
            pretrain_checkpoint_callback,
            LearningRateMonitor("epoch"),
            TQDMProgressBar(refresh_rate=500)
        ],
    )
    trainer.logger._log_graph = False  # If True, we plot the computation graph in tensorboard
    trainer.logger._default_hp_metric = None  # Optional logging argument that we don't need

    L.seed_everything(42)  # To be reproducible
    model = model_pretraining()
    trainer.fit(model, train_loader, val_loader)

    return pretrain_checkpoint_callback.best_model_path


def train_model(pretrained_model_path):
    trainer = L.Trainer(
        default_root_dir=CHECKPOINT_PATH,
        accelerator="auto",
        devices=1,
        num_sanity_val_steps=0,
        max_epochs=MAX_EPOCHS,
        callbacks=[
            checkpoint_callback,
            LearningRateMonitor("epoch"),
            TQDMProgressBar(refresh_rate=500)
        ],
    )
    trainer.logger._log_graph = False  # If True, we plot the computation graph in tensorboard
    trainer.logger._default_hp_metric = None  # Optional logging argument that we don't need

    L.seed_everything(42)  # To be reproducible
    if args.load_from_pretrained:
        model = model_training.load_from_checkpoint(pretrained_model_path)
    else:
        model = model_training()

    trainer.fit(model, train_loader, val_loader)

    # Load the best checkpoint after training
    model = model_training.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)

    # calculate_flops_params_inference(model.model, test_loader)

    # Test best model on validation and test set
    val_result = trainer.test(model, dataloaders=val_loader, verbose=False)
    test_result = trainer.test(model, dataloaders=test_loader, verbose=False)

    acc_result = {"test": test_result[0]["test_acc"], "val": val_result[0]["test_acc"]}
    f1_result = {"test": test_result[0]["test_f1"], "val": val_result[0]["test_f1"]}

    get_clf_report(model, test_loader, CHECKPOINT_PATH, args.class_names)

    return model, acc_result, f1_result


if __name__ == '__main__':

    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_id', type=str, default='TEST')
    parser.add_argument('--data_path', type=str, default=r'data/HAR')

    # Training parameters:
    parser.add_argument('--num_epochs', type=int, default=120)
    parser.add_argument('--pretrain_epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--train_lr', type=float, default=1e-3)
    parser.add_argument('--pretrain_lr', type=float, default=1e-3)

    # Model parameters:
    parser.add_argument('--emb_dim', type=int, default=128)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--masking_ratio', type=float, default=0.4)
    parser.add_argument('--dropout_rate', type=float, default=0.15)
    parser.add_argument('--patch_size', type=int, default=8)

    # PRISM components:
    parser.add_argument('--load_from_pretrained', type=str2bool, default=False, help='False: without pretraining')
    parser.add_argument('--APMB', type=str2bool, default=True)
    parser.add_argument('--BASB', type=str2bool, default=True)
    parser.add_argument('--BASB_ratio', type=float, default=0.5)
    parser.add_argument('--APMB_ratio', type=float, default=0.25)

    args = parser.parse_args()
    DATASET_PATH = args.data_path
    MAX_EPOCHS = args.num_epochs
    print(DATASET_PATH)

    # load from checkpoint
    prefix = 'UEA_' if 'UEA' in DATASET_PATH else 'UCR_' if 'UCR' in DATASET_PATH else ''
    run_description = f"{prefix}{os.path.basename(args.data_path)}_"
    run_description += f"{datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S_')}"
    run_description += f"BASB_{args.BASB}_APMB_{args.APMB}__preTr_{args.load_from_pretrained}__dim{args.emb_dim}_depth{args.depth}__"
    run_description += f"BASB_ratio__{args.BASB_ratio}__APMB_ratio__{args.APMB_ratio}__"
    print(f"========== {run_description} ===========")

    CHECKPOINT_PATH = f"logs/{run_description}"
    pretrain_checkpoint_callback = ModelCheckpoint(
        dirpath=CHECKPOINT_PATH,
        save_top_k=1,
        filename='pretrain-{epoch}',
        monitor='val_loss',
        mode='min'
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=CHECKPOINT_PATH,
        save_top_k=1,
        monitor='val_loss',
        mode='min'
    )

    # Save a copy of this file and configs file as a backup
    save_copy_of_files(pretrain_checkpoint_callback)

    # Ensure that all operations are deterministic on GPU (if used) for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # load datasets ...
    train_loader, val_loader, test_loader = get_datasets(DATASET_PATH, args)
    print("Dataset loaded ...")

    # Get dataset characteristics ...
    args.num_classes = len(np.unique(train_loader.dataset.y_data))
    args.class_names = [str(i) for i in range(args.num_classes)]
    args.seq_len = train_loader.dataset.x_data.shape[-1]
    args.num_channels = train_loader.dataset.x_data.shape[1]

    if args.load_from_pretrained:
        best_model_path = pretrain_model()
    else:
        best_model_path = ''

    model, acc_results, f1_results = train_model(best_model_path)
    print("ACC results", acc_results)
    print("F1  results", f1_results)

    # append result to a text file...
    text_save_dir = "textFiles"
    os.makedirs(text_save_dir, exist_ok=True)
    f = open(f"{text_save_dir}/{args.model_id}.txt", 'a')
    f.write(run_description + "  \n")
    f.write(f"PRISM_{os.path.basename(args.data_path)}_l_{args.depth}" + "  \n")
    f.write('acc:{}, mf1:{}'.format(acc_results, f1_results))
    f.write('\n')
    f.write('\n')
    f.close()