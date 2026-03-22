# Inference script for 3D bounding box estimation.
# Loads trained weights and predicts dimensions + orientation for each
# object in the test set. Writes results to testing/bbox_3d/.
#
# Run train.py first to produce weights.hdf5 and dims_avg.json.

import os
import json

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf

from train import (
    BIN, NORM_H, NORM_W, IMAGENET_MEAN,
    build_model, orientation_loss, compute_angle,
)

# config
IMAGE_DIR     = 'testing/image/'
BOX2D_DIR     = 'testing/bbox_2d/'
BOX3D_DIR     = 'testing/bbox_3d/'
PREVIEW_DIR   = 'Predictions/'
CALIB_DIR     = 'testing/calib/'
WEIGHTS_FILE  = 'weights.hdf5'
DIMS_AVG_FILE = 'dims_avg.json'

# fallback class mean dimensions (KITTI dataset averages)
KITTI_DIMS_AVG = {
    'Car'  : np.array([1.526, 1.628, 3.883]),
    'Truck': np.array([3.247, 2.623, 10.435]),
    'Van'  : np.array([2.187, 1.962, 4.927]),
    'Tram' : np.array([3.234, 2.622, 14.700]),
}


def load_dims_avg(filepath=DIMS_AVG_FILE):
    """Load per-class mean dimensions from JSON, or compute from training labels."""
    if os.path.exists(filepath):
        with open(filepath) as f:
            data = json.load(f)
        print(f"Loaded dims_avg from {filepath}")
        return {k: np.array(v) for k, v in data.items()}

    train_label_dir = 'training/label_2/'
    if os.path.exists(train_label_dir):
        print(f"dims_avg.json not found - computing from {train_label_dir}")
        from train import parse_annotation, IMAGE_DIR as TRAIN_IMAGE_DIR
        _, dims_avg = parse_annotation(train_label_dir, TRAIN_IMAGE_DIR)
        serialisable = {k: v.tolist() for k, v in dims_avg.items() if v.sum() > 0}
        with open(filepath, 'w') as f:
            json.dump(serialisable, f, indent=2)
        print(f"Saved to {filepath}")
        return dims_avg

    print("Warning: using KITTI default dimensions.")
    return KITTI_DIMS_AVG


def preprocess_patch(img_bgr, xmin, ymin, xmax, ymax):
    """Crop, resize to model input size, and subtract BGR mean."""
    h, w  = img_bgr.shape[:2]
    xmin  = max(0, xmin)
    ymin  = max(0, ymin)
    xmax  = min(w - 1, xmax)
    ymax  = min(h - 1, ymax)

    if xmin >= xmax or ymin >= ymax:
        return None, False

    patch = img_bgr[ymin:ymax, xmin:xmax].astype(np.float32)
    if patch.size == 0:
        return None, False

    patch = cv2.resize(patch, (NORM_W, NORM_H))
    patch = patch - IMAGENET_MEAN
    return patch, True


def run_inference(display_limit=15):
    """Run prediction on all test images and write KITTI label files."""
    dims_avg = load_dims_avg()

    model = build_model()
    model.load_weights(WEIGHTS_FILE)
    print(f"Loaded weights from {WEIGHTS_FILE}")

    os.makedirs(BOX3D_DIR,   exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)

    for img_idx, fname in enumerate(sorted(os.listdir(IMAGE_DIR))):
        img_path   = os.path.join(IMAGE_DIR, fname)
        box2d_path = os.path.join(BOX2D_DIR, fname.replace('.png', '.txt'))
        box3d_path = os.path.join(BOX3D_DIR, fname.replace('.png', '.txt'))

        if not os.path.exists(box2d_path):
            print(f"[warn] missing annotation: {box2d_path}")
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"[warn] could not read: {img_path}")
            continue

        out_lines = []

        for raw_line in open(box2d_path):
            fields = raw_line.strip().split()
            if len(fields) < 8:
                out_lines.append(raw_line)
                continue

            obj_class = fields[0]
            xmin = int(float(fields[4]))
            ymin = int(float(fields[5]))
            xmax = int(float(fields[6]))
            ymax = int(float(fields[7]))

            patch, valid = preprocess_patch(img, xmin, ymin, xmax, ymax)
            if not valid:
                out_lines.append(raw_line)
                continue

            pred_dims, pred_orient, pred_conf = model.predict(
                np.expand_dims(patch, 0), verbose=0
            )

            # decode orientation to alpha
            alpha     = compute_angle(pred_orient[0], pred_conf[0])
            fields[3] = f'{alpha:.6f}'

            # decode dimensions: residual + class mean, replace in-place
            class_mean = dims_avg.get(obj_class, dims_avg.get('Car', np.zeros(3)))
            dims = class_mean + pred_dims[0]

            while len(fields) < 15:
                fields.append('0')

            fields[8]  = f'{dims[0]:.6f}'   # h
            fields[9]  = f'{dims[1]:.6f}'   # w
            fields[10] = f'{dims[2]:.6f}'   # l

            out_lines.append(' '.join(fields) + '\n')
            cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (255, 0, 0), 2)

        with open(box3d_path, 'w') as f:
            f.writelines(out_lines)

        if img_idx < display_limit:
            plt.figure(figsize=(12, 5))
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            plt.title(f'Detections - {fname}')
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(PREVIEW_DIR, f'pred_{fname}'), dpi=80)
            plt.close()
            print(f"  Preview: {PREVIEW_DIR}pred_{fname}")

    print(f"\nDone. Predictions written to {BOX3D_DIR}")


if __name__ == '__main__':
    run_inference()
