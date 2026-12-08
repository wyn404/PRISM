export CUDA_VISIBLE_DEVICES=5
for len in 96 192 336 720
do
  python -u main.py \
  --root_path data/ETT-small \
  --pred_len $len \
  --data ETTm2 \
  --data_path ETTm2.csv \
  --seq_len 512 \
  --emb_dim 128 \
  --depth 1 \
  --batch_size 512 \
  --dropout 0.9 \
  --patch_size 64 \
  --train_epochs 10 \
  --basb_ratio 0.9 \
  --apmb_ratio 0.5 \
  # --APMB False
done

