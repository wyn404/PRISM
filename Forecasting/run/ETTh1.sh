export CUDA_VISIBLE_DEVICES=3
for len in 96 192 336 720
do
  python -u main.py \
  --root_path data/ETT-small \
  --pred_len $len \
  --data ETTh1 \
  --data_path ETTh1.csv \
  --seq_len 512 \
  --emb_dim 64 \
  --depth 1 \
  --batch_size 512 \
  --dropout 0.3 \
  --patch_size 32 \
  --train_epochs 10 \
  --basb_ratio 0.1 \
  --apmb_ratio 0.5 \
  # --APMB False
done

