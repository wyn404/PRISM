export CUDA_VISIBLE_DEVICES=4

for dataPath in ArticularyWordRecognition
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.1 \
  --model_id UEA_datasets
done

for dataPath in AtrialFibrillation
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.4 \
  --APMB_ratio 0.4 \
  --model_id UEA_datasets
done

for dataPath in BasicMotions
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.1 \
  --model_id UEA_datasets
done

for dataPath in Cricket
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.6 \
  --model_id UEA_datasets
done

for dataPath in Epilepsy
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.2 \
  --model_id UEA_datasets
done

for dataPath in EthanolConcentration
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.3 \
  --APMB_ratio 0.2 \
  --model_id UEA_datasets
done

for dataPath in FaceDetection
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.3 \
  --APMB_ratio 0.7 \
  --model_id UEA_datasets
done

for dataPath in FingerMovements
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.1 \
  --model_id UEA_datasets
done

for dataPath in HandMovementDirection
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.3 \
  --model_id UEA_datasets
done

for dataPath in Handwriting
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.3 \
  --APMB_ratio 0.8 \
  --model_id UEA_datasets
done

for dataPath in Heartbeat
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.4 \
  --model_id UEA_datasets
done

for dataPath in Libras
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.5 \
  --APMB_ratio 0.3 \
  --model_id UEA_datasets
done

for dataPath in LSST
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.4 \
  --APMB_ratio 0.1 \
  --model_id UEA_datasets
done

for dataPath in NATOPS
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.5 \
  --APMB_ratio 0.3 \
  --model_id UEA_datasets
done

for dataPath in PEMS-SF
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.2 \
  --model_id UEA_datasets
done

for dataPath in PenDigits
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.5 \
  --model_id UEA_datasets
done

for dataPath in PhonemeSpectra
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.4 \
  --APMB_ratio 0.4 \
  --model_id UEA_datasets
done

for dataPath in RacketSports
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.9 \
  --model_id UEA_datasets
done

for dataPath in SelfRegulationSCP1
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.9 \
  --APMB_ratio 0.8 \
  --model_id UEA_datasets
done

for dataPath in SelfRegulationSCP2
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.3 \
  --APMB_ratio 0.2 \
  --model_id UEA_datasets
done

for dataPath in UWaveGestureLibrary
do
  python -u main.py \
  --data_path data/UEA/${dataPath} \
  --emb_dim 256 \
  --depth 3 \
  --BASB_ratio 0.9 \
  --APMB_ratio 0.2 \
  --model_id UEA_datasets
done


