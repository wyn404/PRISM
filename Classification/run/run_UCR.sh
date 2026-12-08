export CUDA_VISIBLE_DEVICES=5

for dataPath in Adiac
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.5 \
  --model_id UCR_datasets
done

for dataPath in ArrowHead
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.8 \
  --model_id UCR_datasets
done

for dataPath in Beef
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.2 \
  --model_id UCR_datasets
done

for dataPath in BeetleFly
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.7 \
  --APMB_ratio 0.4 \
  --model_id UCR_datasets
done

for dataPath in BirdChicken
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.25 \
  --model_id UCR_datasets
done

for dataPath in CBF
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.25 \
  --APMB_ratio 0.9 \
  --model_id UCR_datasets
done

for dataPath in Car
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.2 \
  --model_id UCR_datasets
done

for dataPath in ChlorineConcentration
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.75 \
  --APMB_ratio 0.3 \
  --model_id UCR_datasets
done

for dataPath in CinCECGTorso
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.7 \
  --APMB_ratio 0.2 \
  --model_id UCR_datasets
done

for dataPath in Coffee
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.2 \
  --model_id UCR_datasets
done

for dataPath in Computers
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.3 \
  --APMB_ratio 0.4 \
  --model_id UCR_datasets
done

for dataPath in CricketX
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.3 \
  --model_id UCR_datasets
done

for dataPath in CricketY
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.8 \
  --model_id UCR_datasets
done

for dataPath in CricketZ
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.1 \
  --model_id UCR_datasets
done

for dataPath in DistalPhalanxOutlineAgeGroup
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.3 \
  --APMB_ratio 0.6 \
  --model_id UCR_datasets
done

for dataPath in DistalPhalanxOutlineCorrect
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.8 \
  --APMB_ratio 0.5 \
  --model_id UCR_datasets
done

for dataPath in DistalPhalanxTW
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.4 \
  --APMB_ratio 0.75 \
  --model_id UCR_datasets
done

for dataPath in Earthquakes
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.5 \
  --APMB_ratio 0.3 \
  --model_id UCR_datasets
done

for dataPath in ECG200
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.3 \
  --model_id UCR_datasets
done

for dataPath in ECG5000
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.3 \
  --APMB_ratio 0.5 \
  --model_id UCR_datasets
done

for dataPath in ElectricDevices
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.3 \
  --model_id UCR_datasets
done

for dataPath in FaceAll
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.25 \
  --APMB_ratio 0.25 \
  --model_id UCR_datasets
done

for dataPath in FaceFour
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.2 \
  --model_id UCR_datasets
done

for dataPath in FacesUCR
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.25 \
  --APMB_ratio 0.9 \
  --model_id UCR_datasets
done

for dataPath in Fish
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.4 \
  --model_id UCR_datasets
done

for dataPath in FordA
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.3 \
  --APMB_ratio 0.75 \
  --model_id UCR_datasets
done

for dataPath in FordB
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.9 \
  --model_id UCR_datasets
done

for dataPath in GunPoint
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.7 \
  --model_id UCR_datasets
done

for dataPath in Ham
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.3 \
  --APMB_ratio 0.4 \
  --model_id UCR_datasets
done

for dataPath in HandOutlines
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.8 \
  --APMB_ratio 0.25 \
  --model_id UCR_datasets
done

for dataPath in Haptics
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.2 \
  --model_id UCR_datasets
done

for dataPath in Herring
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.3 \
  --model_id UCR_datasets
done

for dataPath in InlineSkate
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.25 \
  --APMB_ratio 0.7 \
  --model_id UCR_datasets
done

for dataPath in InsectWingbeatSound
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.25 \
  --APMB_ratio 0.4 \
  --model_id UCR_datasets
done

for dataPath in ItalyPowerDemand
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.8 \
  --APMB_ratio 0.75 \
  --model_id UCR_datasets
done

for dataPath in LargeKitchenAppliances
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.1 \
  --model_id UCR_datasets
done

for dataPath in Lightning7
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.5 \
  --model_id UCR_datasets
done

for dataPath in Mallat
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.4 \
  --APMB_ratio 0.4 \
  --model_id UCR_datasets
done

for dataPath in Meat
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.2 \
  --model_id UCR_datasets
done

for dataPath in MedicalImages
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.4 \
  --APMB_ratio 0.6 \
  --model_id UCR_datasets
done

for dataPath in MiddlePhalanxOutlineAgeGroup
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.4 \
  --model_id UCR_datasets
done

for dataPath in MiddlePhalanxOutlineCorrect
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.5 \
  --APMB_ratio 0.4 \
  --model_id UCR_datasets
done

for dataPath in MiddlePhalanxTW
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.5 \
  --model_id UCR_datasets
done

for dataPath in MoteStrain
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.25 \
  --model_id UCR_datasets
done

for dataPath in NonInvasiveFetalECGThorax1
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.7 \
  --model_id UCR_datasets
done

for dataPath in NonInvasiveFetalECGThorax2
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.1 \
  --model_id UCR_datasets
done

for dataPath in OliveOil
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.5 \
  --APMB_ratio 0.8 \
  --model_id UCR_datasets
done

for dataPath in OSULeaf
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.5 \
  --APMB_ratio 0.25 \
  --model_id UCR_datasets
done

for dataPath in PhalangesOutlinesCorrect
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.4 \
  --APMB_ratio 0.1 \
  --model_id UCR_datasets
done

for dataPath in Plane
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.25 \
  --APMB_ratio 0.2 \
  --model_id UCR_datasets
done

for dataPath in ProximalPhalanxOutlineAgeGroup
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.5 \
  --APMB_ratio 0.75 \
  --model_id UCR_datasets
done

for dataPath in ProximalPhalanxOutlineCorrect
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.3 \
  --APMB_ratio 0.4 \
  --model_id UCR_datasets
done

for dataPath in ProximalPhalanxTW
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.9 \
  --model_id UCR_datasets
done

for dataPath in RefrigerationDevices
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.9 \
  --APMB_ratio 0.7 \
  --model_id UCR_datasets
done

for dataPath in ScreenType
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.5 \
  --APMB_ratio 0.5 \
  --model_id UCR_datasets
done

for dataPath in ShapeletSim
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.5 \
  --model_id UCR_datasets
done

for dataPath in ShapesAll
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.2 \
  --model_id UCR_datasets
done

for dataPath in SmallKitchenAppliances
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.4 \
  --APMB_ratio 0.2 \
  --model_id UCR_datasets
done

for dataPath in SonyAIBORobotSurface2
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.6 \
  --model_id UCR_datasets
done

for dataPath in StarLightCurves
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.6 \
  --model_id UCR_datasets
done

for dataPath in Strawberry
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.1 \
  --model_id UCR_datasets
done

for dataPath in SwedishLeaf
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.8 \
  --model_id UCR_datasets
done

for dataPath in SyntheticControl
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.75 \
  --model_id UCR_datasets
done

for dataPath in ToeSegmentation1
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.75 \
  --APMB_ratio 0.3 \
  --model_id UCR_datasets
done

for dataPath in ToeSegmentation2
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.75 \
  --model_id UCR_datasets
done

for dataPath in Trace
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.1 \
  --model_id UCR_datasets
done

for dataPath in TwoLeadECG
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.3 \
  --APMB_ratio 0.3 \
  --model_id UCR_datasets
done

for dataPath in TwoPatterns
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.4 \
  --APMB_ratio 0.2 \
  --model_id UCR_datasets
done

for dataPath in UWaveGestureLibraryX
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.9 \
  --APMB_ratio 0.6 \
  --model_id UCR_datasets
done

for dataPath in UWaveGestureLibraryY
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.7 \
  --APMB_ratio 0.4 \
  --model_id UCR_datasets
done

for dataPath in UWaveGestureLibraryZ
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.8 \
  --APMB_ratio 0.1 \
  --model_id UCR_datasets
done

for dataPath in UWaveGestureLibraryAll
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.25 \
  --APMB_ratio 0.75 \
  --model_id UCR_datasets
done

for dataPath in Wafer
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.8 \
  --model_id UCR_datasets
done

for dataPath in Wine
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.9 \
  --APMB_ratio 0.2 \
  --model_id UCR_datasets
done

for dataPath in WordSynonyms
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.4 \
  --model_id UCR_datasets
done

for dataPath in Worms
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.2 \
  --model_id UCR_datasets
done

for dataPath in WormsTwoClass
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.1 \
  --APMB_ratio 0.25 \
  --model_id UCR_datasets
done

for dataPath in Yoga
do
  python -u main.py \
  --data_path data/UCR/${dataPath} \
  --emb_dim 256 \
  --depth 2 \
  --BASB_ratio 0.2 \
  --APMB_ratio 0.3 \
  --model_id UCR_datasets
done
