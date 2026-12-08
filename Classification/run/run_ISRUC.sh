export CUDA_VISIBLE_DEVICES=4

for dataPath in ISRUC
do
  python -u main.py \
  --data_path data/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.1 \
  --model_id ${dataPath}_datasets
done
