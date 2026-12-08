export CUDA_VISIBLE_DEVICES=7
for len in 96 192 336 720
do
  python -u main.py \
  --root_path data/electricity \
  --pred_len $len \
  --data custom \
  --data_path electricity.csv \
  --seq_len 512 \
  --emb_dim 128 \
  --depth 1 \
  --batch_size 64 \
  --dropout 0.1 \
  --patch_size 32 \
  --train_epochs 10 \
  --basb_ratio 0.4 \
  --apmb_ratio 0.4 \
  # --BASB False
done
