export CUDA_VISIBLE_DEVICES=4
for len in 96 192 336 720
do
  python -u main.py \
  --root_path data/exchange_rate \
  --pred_len $len \
  --data custom \
  --data_path exchange_rate.csv \
  --seq_len 64 \
  --emb_dim 64 \
  --depth 1 \
  --batch_size 64 \
  --dropout 0.55 \
  --patch_size 64 \
  --train_epochs 10 \
  # --BASB False
done
