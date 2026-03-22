# Visualisation script for 3D bounding box estimation.
#
# Modes:
#   train_video  - draw ground-truth 3D boxes on training images -> Video/kitti_3D.avi
#   test_video   - draw predicted 3D boxes on test images -> PredictionVideo/output.avi
#                  (run predict.py first)
#
# Usage:
#   python visualize.py --mode train_video
#   python visualize.py --mode test_video [--max_frames 30]

import os
import argparse

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# config
LABEL_DIR_TRAIN = 'training/label_2/'
IMAGE_DIR_TRAIN = 'training/image_2/'
CALIB_DIR_TRAIN = 'training/calib/'

IMAGE_DIR_TEST  = 'testing/image/'
BOX3D_DIR_TEST  = 'testing/bbox_3d/'
CALIB_DIR_TEST  = 'testing/calib/'

TRAIN_VIDEO_OUT = 'Video/kitti_3D.avi'
TEST_VIDEO_OUT  = 'PredictionVideo/output.avi'


def box_3d_corners(dims, center, rot_y):
    """Compute 8 corners of a 3D box in camera coordinates."""
    h, w, l = dims
    corners = np.array([
        [ l/2,  0,    w/2],
        [ l/2,  0,   -w/2],
        [-l/2,  0,   -w/2],
        [-l/2,  0,    w/2],
        [ l/2, -h,    w/2],
        [ l/2, -h,   -w/2],
        [-l/2, -h,   -w/2],
        [-l/2, -h,    w/2],
    ], dtype=np.float64)

    R = np.array([
        [ np.cos(rot_y), 0, np.sin(rot_y)],
        [             0, 1,             0],
        [-np.sin(rot_y), 0, np.cos(rot_y)],
    ])
    return (R @ corners.T).T + np.array(center)


def project_to_image(corners_3d, P):
    """Project (N, 3) 3D points to (N, 2) image pixels via 3x4 matrix P."""
    N     = corners_3d.shape[0]
    pts_h = np.hstack([corners_3d, np.ones((N, 1))])
    pts   = (P @ pts_h.T).T
    return pts[:, :2] / pts[:, 2:3]


def draw_box_3d(image, pts_2d, color=(0, 255, 0), thickness=2):
    """Draw 3D box wireframe from 8 projected corner points."""
    c = pts_2d.astype(np.int32)
    for i in range(4):
        cv2.line(image, tuple(c[i]),   tuple(c[(i+1) % 4]),     color, thickness)
        cv2.line(image, tuple(c[i+4]), tuple(c[(i+1) % 4 + 4]), color, thickness)
        cv2.line(image, tuple(c[i]),   tuple(c[i+4]),            color, thickness)


def read_P2(calib_file):
    """Read the 3x4 P2 projection matrix from a KITTI calib file."""
    with open(calib_file) as f:
        for line in f:
            if line.startswith('P2:'):
                vals = [float(v) for v in line.strip().split()[1:]]
                return np.array(vals, dtype=np.float64).reshape(3, 4)
    raise ValueError(f"P2 not found in {calib_file}")


def make_train_video(max_frames=30):
    """Render ground-truth 3D boxes on training images and save as AVI."""
    os.makedirs(os.path.dirname(TRAIN_VIDEO_OUT), exist_ok=True)

    images = sorted(os.listdir(IMAGE_DIR_TRAIN))[:max_frames]
    writer = None

    for fname in images:
        img_path   = os.path.join(IMAGE_DIR_TRAIN, fname)
        calib_path = os.path.join(CALIB_DIR_TRAIN, fname.replace('.png', '.txt'))
        label_path = os.path.join(LABEL_DIR_TRAIN, fname.replace('.png', '.txt'))

        if not (os.path.exists(calib_path) and os.path.exists(label_path)):
            continue

        P2    = read_P2(calib_path)
        image = cv2.imread(img_path)
        if image is None:
            continue

        if writer is None:
            h, w   = image.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            writer = cv2.VideoWriter(TRAIN_VIDEO_OUT, fourcc, 1.0, (w, h))

        for raw in open(label_path):
            fields = raw.strip().split()
            if len(fields) < 15:
                continue
            dims   = np.array([float(fields[8]),  float(fields[9]),  float(fields[10])])
            center = np.array([float(fields[11]), float(fields[12]), float(fields[13])])
            alpha  = float(fields[3])
            rot_y  = alpha + np.arctan2(center[0], center[2])

            corners = box_3d_corners(dims, center, rot_y)
            pts_2d  = project_to_image(corners, P2)
            draw_box_3d(image, pts_2d, color=(0, 255, 0))

        if image.shape[1] != w or image.shape[0] != h:
            image = cv2.resize(image, (w, h))

        writer.write(image)

    if writer:
        writer.release()
        print(f"Saved: {TRAIN_VIDEO_OUT}")
    else:
        print("[warn] No training images found.")


def make_test_video(max_frames=30, stills_limit=15):
    """Render predicted 3D boxes on test images and save as AVI."""
    if not os.path.isdir(BOX3D_DIR_TEST) or not os.listdir(BOX3D_DIR_TEST):
        print("No predictions found in testing/bbox_3d/. Run predict.py first.")
        return

    os.makedirs(os.path.dirname(TEST_VIDEO_OUT), exist_ok=True)

    images = sorted(os.listdir(IMAGE_DIR_TEST))[:max_frames]
    writer = None

    for idx, fname in enumerate(images):
        img_path   = os.path.join(IMAGE_DIR_TEST, fname)
        pred_path  = os.path.join(BOX3D_DIR_TEST, fname.replace('.png', '.txt'))
        calib_path = os.path.join(CALIB_DIR_TEST, fname.replace('.png', '.txt'))

        if not (os.path.exists(pred_path) and os.path.exists(calib_path)):
            continue

        P2    = read_P2(calib_path)
        image = cv2.imread(img_path)
        if image is None:
            continue

        if writer is None:
            h, w   = image.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            writer = cv2.VideoWriter(TEST_VIDEO_OUT, fourcc, 1.0, (w, h))

        for raw in open(pred_path):
            fields = raw.strip().split()
            if len(fields) < 14:
                continue
            dims   = np.array([float(fields[8]),  float(fields[9]),  float(fields[10])])
            center = np.array([float(fields[11]), float(fields[12]), float(fields[13])])
            alpha  = float(fields[3])
            rot_y  = alpha + np.arctan2(center[0], center[2])

            corners = box_3d_corners(dims, center, rot_y)
            pts_2d  = project_to_image(corners, P2)
            draw_box_3d(image, pts_2d, color=(0, 0, 255), thickness=3)

        # resize to match writer dimensions if image size differs
        if image.shape[1] != w or image.shape[0] != h:
            image = cv2.resize(image, (w, h))

        writer.write(image)

        if idx < stills_limit:
            plt.figure(figsize=(12, 5))
            plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            plt.title(f'Predicted 3D Boxes - {fname}')
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join('PredictionVideo', f'frame_{fname}'), dpi=80)
            plt.close()

    if writer:
        writer.release()
        print(f"Saved: {TEST_VIDEO_OUT}")
    else:
        print("[warn] No matched prediction/calib pairs found.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='3D bounding box visualisation')
    parser.add_argument('--mode', choices=['train_video', 'test_video'],
                        default='test_video')
    parser.add_argument('--max_frames', type=int, default=30)
    args = parser.parse_args()

    if args.mode == 'train_video':
        make_train_video(max_frames=args.max_frames)
    else:
        make_test_video(max_frames=args.max_frames)
