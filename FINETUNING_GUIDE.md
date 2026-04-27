# Fine-Tuning on Roboflow Kick-and-Punch Dataset

## Overview
This guide walks you through fine-tuning the Octagon Oracle model on real-labeled Roboflow data instead of pseudo-labels.

**Benefits:**
- Real ground-truth labels for kick, punch, stand, grappling
- Improves model robustness on diverse kick variations
- Faster convergence with fewer epochs
- Better generalization to real-world videos

## Pipeline Overview

```
┌─────────────────────────────────────┐
│ Download Roboflow Dataset (2000+ images)
│ - 4 classes: kick, punch, stand, grappling
│ - YOLO bounding box format
└──────────────────┬──────────────────┘
                   ↓
┌─────────────────────────────────────┐
│ Extract Poses from Images (MoveNet)
│ - 17 COCO keypoints per image
│ - Convert to 12D feature vectors
│ - Map true labels from Roboflow
└──────────────────┬──────────────────┘
                   ↓
┌─────────────────────────────────────┐
│ Fine-Tune Pre-trained Model
│ - Load trained model (90%+ accurate)
│ - Train on REAL labels (not pseudo)
│ - Lower learning rate (1e-4)
│ - 15 epochs (not 25)
└──────────────────┬──────────────────┘
                   ↓
┌─────────────────────────────────────┐
│ Deploy Fine-Tuned Model
│ - Better kick detection
│ - Handles diverse action variations
└─────────────────────────────────────┘
```

## Step 1: Get Roboflow API Key

1. Go to https://app.roboflow.com/settings/account
2. Copy your **Private API Key**
3. Keep it safe (don't commit to git)

## Step 2: Download Dataset

```powershell
cd C:\Users\iLaptop.pk\OneDrive\Desktop\Projects\OCTAGONOMER

python Punch_DL/download_roboflow_dataset.py `
  --api-key YOUR_API_KEY_HERE `
  --output-dir ./roboflow_data
```

**Expected output:**
- 2000+ images in `train/`, `valid/`, `test/` directories
- YOLO format label files (.txt)
- `data.yaml` with class definitions

## Step 3: Extract Poses from Images

```powershell
# This extracts MoveNet poses from all images and converts to features
python Punch_DL/extract_roboflow_poses.py `
  --data-dir ./roboflow_data `
  --output-dir ./roboflow_poses
```

**What it does:**
- Loads each image
- Extracts 17 COCO keypoints using MoveNet
- Computes 12D features (angles, velocities, extensions)
- Maps Roboflow labels to our action classes
- Saves as `roboflow_poses.json` (~100MB)

**Expected time:** 30-60 minutes (depends on image count)

**Output:**
```
roboflow_poses.json:
{
  "train": [...],
  "valid": [...],
  "test": [...]
}
```

## Step 4: Fine-Tune the Model

```powershell
# Fine-tune on real Roboflow labels
python Punch_DL/finetune.py `
  --roboflow-data ./roboflow_poses `
  --pretrained-model ./Punch_DL/models/mma_strike_model.pt `
  --epochs 15 `
  --batch-size 16 `
  --lr 1e-4 `
  --out ./Punch_DL/models/mma_strike_model_finetuned.pt
```

**Key parameters:**
- `--lr 1e-4`: Lower learning rate (preserves pretrained knowledge)
- `--epochs 15`: Fewer epochs needed (fewer data iterations)
- `--batch-size 16`: Smaller batches for stable learning

**Expected output:**
```
Epoch 01 | train_loss=0.5234 | val_loss=0.3821 | val_acc=0.8234
Epoch 02 | train_loss=0.3012 | val_loss=0.2145 | val_acc=0.8912
Epoch 03 | train_loss=0.1823 | val_loss=0.1456 | val_acc=0.9234
...
```

**Expected improvement:**
- Better kick detection (main goal)
- More robust to camera angles
- Better handles punch variations (jab vs hook)

## Step 5: Test Fine-Tuned Model

```powershell
# Test on your boxing video
python Punch_DL/infer.py `
  --video Octagon/frontend/public/test-boxing.mp4 `
  --model ./Punch_DL/models/mma_strike_model_finetuned.pt `
  --frame-stride 2 `
  --max-frames 180
```

Expected output should now show:
- Better kick classification confidence
- More nuanced punch detection (jab vs hook)
- Improved component scores

## Step 6: Deploy Fine-Tuned Model (Optional)

Once satisfied with results:

```powershell
# Backup original model
Copy-Item "./Punch_DL/models/mma_strike_model.pt" `
           "./Punch_DL/models/mma_strike_model_backup.pt"

# Use fine-tuned as new default
Copy-Item "./Punch_DL/models/mma_strike_model_finetuned.pt" `
          "./Punch_DL/models/mma_strike_model.pt"

# Rebuild backend to use new model
cd Octagon/backend
npm run build
```

## Troubleshooting

### "No data found in dataset"
- Check that Roboflow download succeeded
- Verify `images/` and `labels/` directories exist
- Re-run download with correct API key

### "CUDA out of memory"
- Reduce batch size: `--batch-size 8`
- Reduce max frames: `--max-frames 120`

### "Model training is too slow"
- This is normal! MoveNet pose extraction is CPU-intensive
- First run (pose extraction) takes 30-60 minutes
- Fine-tuning itself is much faster (1-2 minutes per epoch)

### "Validation accuracy not improving"
- Try longer training: `--epochs 25`
- Try lower learning rate: `--lr 5e-5`
- Check data quality in `roboflow_poses.json`

## File Structure After Fine-Tuning

```
OCTAGONOMER/
├── Punch_DL/
│   ├── download_roboflow_dataset.py      (NEW)
│   ├── extract_roboflow_poses.py         (NEW)
│   ├── finetune.py                       (NEW)
│   ├── models/
│   │   ├── mma_strike_model.pt           (original)
│   │   ├── mma_strike_model_finetuned.pt (NEW - fine-tuned)
│   │   └── mma_strike_training_meta_finetuned.json (NEW)
│   └── ...
├── roboflow_data/                        (NEW - 2000+ images)
│   ├── images/
│   │   ├── train/
│   │   ├── valid/
│   │   └── test/
│   ├── labels/
│   │   ├── train/
│   │   ├── valid/
│   │   └── test/
│   └── data.yaml
└── roboflow_poses/                       (NEW - extracted features)
    └── roboflow_poses.json
```

## Key Differences: Pseudo-Labeling vs Fine-Tuning

### Pseudo-Labeling (Current)
- Uses **heuristic rules** to guess action from features
- Rule examples:
  - "If ankle_height > 0.15 and foot_velocity > 0.015 → kick"
  - "If elbow < 120 and wrist_vel > 0.02 → hook"
- ✓ No labeled data needed
- ✗ Rules can be wrong (low 90% accuracy)
- ✗ Brittle to edge cases

### Fine-Tuning on Roboflow
- Uses **real human-annotated labels** from 2000+ images
- Ground truth: "This image contains a kick" (from Roboflow)
- ✓ More accurate (potentially 95%+)
- ✓ Robust to diverse kick styles
- ✓ Better generalization
- ✗ Requires labeled dataset
- ✗ Longer initial setup (pose extraction ~1 hour)

## Next Steps

1. Get API key from app.roboflow.com/settings/account
2. Run download script
3. Run pose extraction (takes time, but only once)
4. Run fine-tuning
5. Test on your videos
6. Deploy if satisfied

Questions? Check logs and error messages - they're descriptive!
