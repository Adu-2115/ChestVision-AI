# Step 0 - honest baseline. Run from the repo root with the torch_gpu conda env active:
#   conda activate torch_gpu
#   .\experiments\run_baseline.ps1
$ErrorActionPreference = 'Continue'
$DS = 'D:\Datasets\CheXpert-v1.0-small'

# 1) patient-level splits (prints how much the OLD split leaked)
python -m src.splits --dataset-root $DS

# 2) re-evaluate the EXISTING models on the untouched test split and on the official valid set
foreach ($split in 'test', 'official_valid') {
  python -m src.evaluate --checkpoint checkpoints_efficientnet\efficientnet_best_model_calibrated.pth --model efficientnet --split $split --name "legacy_effnet_$split" --dataset-root $DS
  python -m src.evaluate --checkpoint checkpoints_mobilenet\mobilenet_best_model_calibrated.pth --model mobilenet --split $split --name "legacy_mobilenet_$split" --dataset-root $DS
}

# 3) how much does the existing EfficientNet lean on age/sex? (same model, demographics removed)
python -m src.evaluate --checkpoint checkpoints_efficientnet\efficientnet_best_model_calibrated.pth --model efficientnet --split test --demo-mode missing --name legacy_effnet_test_demo_missing --dataset-root $DS
