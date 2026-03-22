# 3D Bounding Box Estimation

Estimates 3D bounding box dimensions and orientation for vehicles from 2D image patches using a VGG-style CNN trained on the KITTI dataset.

## How it works

The model takes a cropped 2D image patch of a vehicle and predicts:
- **Dimensions** (height, width, length) as residuals from the class mean
- **Orientation** (alpha angle) using a 2-bin anchor encoding

It does not predict location — the 3D box is placed at the ground-truth location for visualisation.

## Setup

```bash
pip install -r requirements.txt
```

## Data structure

```
training/
  image_2/   # training images
  label_2/   # KITTI format labels (15 fields)
  calib/     # camera calibration files

testing/
  image/     # test images
  bbox_2d/   # ground-truth 2D+3D labels (used as input)
  calib/     # camera calibration files
```

## Run

```bash
# 1. Train
python train.py

# 2. Predict
python predict.py

# 3. Evaluate
python evaluate.py

# 4. Visualise
python visualize.py --mode test_video
python visualize.py --mode train_video
```

## Outputs (created at runtime)

| Path | Description |
|------|-------------|
| `weights.hdf5` | Best model checkpoint |
| `dims_avg.json` | Per-class mean dimensions |
| `testing/bbox_3d/` | Predicted KITTI labels |
| `Predictions/` | 2D bbox preview images |
| `PredictionVideo/output.avi` | Predicted 3D boxes on test images |
| `Video/kitti_3D.avi` | Ground-truth 3D boxes on training images |

## Config (train.py)

| Parameter | Default | Notes |
|-----------|---------|-------|
| `MAX_EPOCHS` | 5 | Increase to 15 for better accuracy |
| `STEPS_PER_EPOCH_CAP` | 100 | Increase to 374 to use full dataset per epoch |
| `BATCH_SIZE` | 8 | Lower to 4 if running out of memory |

## Results (5 epochs)

| Class | N | MAE-h | MAE-w | MAE-l | MAE-α |
|-------|---|-------|-------|-------|-------|
| Car | 386 | 0.101 | 0.074 | 0.338 | 74° |
| Truck | 15 | 0.566 | 0.173 | 3.107 | 45° |
| Van | 38 | 0.272 | 0.119 | 0.662 | 84° |
| ALL | 443 | 0.132 | 0.083 | 0.521 | 74° |
