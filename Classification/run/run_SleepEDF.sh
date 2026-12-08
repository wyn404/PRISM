export CUDA_VISIBLE_DEVICES=6

for dataPath in SleepEDF
do
  python -u main.py \
  --data_path data/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.6 \
  --model_id ${dataPath}_datasets
done
