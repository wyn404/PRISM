export CUDA_VISIBLE_DEVICES=7

for dataPath in UCIHAR
do
  python -u main.py \
  --data_path data/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.5 \
  --APMB_ratio 0.7 \
  --model_id ${dataPath}_datasets
done