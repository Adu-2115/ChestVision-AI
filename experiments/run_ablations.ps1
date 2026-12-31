# Ablation queue - runs unattended, one run at a time.
#   conda activate torch_gpu
#   New-Item -ItemType Directory -Force runs | Out-Null
#   .\experiments\run_ablations.ps1 *> runs\queue.log
# Fast protocol: 25% of train patients, 8 epochs, same seed. Change ONE thing per run.
# Differences below ~0.005 mean AUC are within noise for a single seed.
$ErrorActionPreference = 'Continue'
$DS   = 'D:\Datasets\CheXpert-v1.0-small'
$FAST = @('--train-frac', '0.25', '--epochs', '8', '--dataset-root', $DS)

python -m src.train_exp --run-name a0_baseline @FAST
python -m src.train_exp --run-name a1_image_only @FAST --demo none
python -m src.train_exp --run-name a2_demo_dropout @FAST --demo dropout
python -m src.train_exp --run-name a5_clahe_fixed @FAST --clahe fixed
python -m src.train_exp --run-name a4_label_smooth @FAST --label-policy smooth
python -m src.train_exp --run-name a3_img320 @FAST --img-size 320

# Compare val AUC in runs\<name>\summary.json, then evaluate the winners ONCE on test:
#   python -m src.evaluate --checkpoint runs\a0_baseline\calibrated.pth --model efficientnet --split test --name a0_test
