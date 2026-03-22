# Evaluation script for 3D bounding box predictions.
# Compares testing/bbox_3d/ (predictions) against testing/bbox_2d/ (ground truth).
#
# Metrics: MAE per dimension (h, w, l), RMSE across all dims, mean angle error.
# Usage:
#   python evaluate.py
#   python evaluate.py --gt_dir testing/bbox_2d/ --pred_dir testing/bbox_3d/

import os
import argparse
import numpy as np

GT_DIR   = 'testing/bbox_2d/'
PRED_DIR = 'testing/bbox_3d/'
VEHICLES = ['Car', 'Truck', 'Van', 'Tram']


def angle_diff(a, b):
    """Signed angular difference wrapped to (-pi, pi]."""
    d = a - b
    return (d + np.pi) % (2.0 * np.pi) - np.pi


def _row(label, n, mae_h, mae_w, mae_l, rmse, mae_a_deg):
    return (f"{label:<10}  {n:>5}  "
            f"{mae_h:>8.3f}  {mae_w:>8.3f}  {mae_l:>8.3f}  "
            f"{rmse:>9.3f}  {mae_a_deg:>9.2f}°")


def evaluate(gt_dir=GT_DIR, pred_dir=PRED_DIR):
    if not os.path.isdir(pred_dir) or not os.listdir(pred_dir):
        print(f"No predictions found in {pred_dir}. Run predict.py first.")
        return

    records = {v: {'err_h': [], 'err_w': [], 'err_l': [], 'err_a': [],
                   'bias_h': [], 'bias_w': [], 'bias_l': []}
               for v in VEHICLES}
    missing = 0
    skipped = 0
    total   = 0

    for fname in sorted(os.listdir(gt_dir)):
        gt_path   = os.path.join(gt_dir,   fname)
        pred_path = os.path.join(pred_dir, fname)

        if not os.path.exists(pred_path):
            missing += 1
            continue

        gt_lines   = open(gt_path).readlines()
        pred_lines = open(pred_path).readlines()

        if len(gt_lines) != len(pred_lines):
            print(f"[warn] {fname}: line count mismatch, skipping.")
            skipped += 1
            continue

        for gt_raw, pred_raw in zip(gt_lines, pred_lines):
            gt_f   = gt_raw.strip().split()
            pred_f = pred_raw.strip().split()

            if len(gt_f) < 15 or len(pred_f) < 15:
                skipped += 1
                continue

            cls = gt_f[0]
            if cls not in VEHICLES:
                continue

            total += 1
            gt_dims   = np.array([float(gt_f[8]),   float(gt_f[9]),   float(gt_f[10])])
            pred_dims = np.array([float(pred_f[8]), float(pred_f[9]), float(pred_f[10])])
            gt_alpha   = float(gt_f[3])
            pred_alpha = float(pred_f[3])

            records[cls]['err_h'].append(abs(pred_dims[0] - gt_dims[0]))
            records[cls]['err_w'].append(abs(pred_dims[1] - gt_dims[1]))
            records[cls]['err_l'].append(abs(pred_dims[2] - gt_dims[2]))
            records[cls]['err_a'].append(abs(angle_diff(pred_alpha, gt_alpha)))
            records[cls]['bias_h'].append(pred_dims[0] - gt_dims[0])
            records[cls]['bias_w'].append(pred_dims[1] - gt_dims[1])
            records[cls]['bias_l'].append(pred_dims[2] - gt_dims[2])

    hdr = (f"\n{'Class':<10}  {'N':>5}  "
           f"{'MAE-h':>8}  {'MAE-w':>8}  {'MAE-l':>8}  "
           f"{'RMSE-dims':>9}  {'MAE-alpha':>10}")
    sep = "-" * 70

    print("\n3D Bounding Box Estimation - Evaluation Results")
    print(sep)
    print(hdr)
    print(sep)

    all_errs = {'err_h': [], 'err_w': [], 'err_l': [], 'err_a': []}

    for cls in VEHICLES:
        r = records[cls]
        n = len(r['err_h'])
        if n == 0:
            print(f"{cls:<10}  {'--':>5}  (no predictions)")
            continue

        mae_h = float(np.mean(r['err_h']))
        mae_w = float(np.mean(r['err_w']))
        mae_l = float(np.mean(r['err_l']))
        rmse  = float(np.sqrt(np.mean(
            [e**2 for e in r['err_h'] + r['err_w'] + r['err_l']])))
        mae_a = float(np.degrees(np.mean(r['err_a'])))
        print(_row(cls, n, mae_h, mae_w, mae_l, rmse, mae_a))

        for key in all_errs:
            all_errs[key] += r[key]

    if all_errs['err_h']:
        n     = len(all_errs['err_h'])
        mae_h = float(np.mean(all_errs['err_h']))
        mae_w = float(np.mean(all_errs['err_w']))
        mae_l = float(np.mean(all_errs['err_l']))
        rmse  = float(np.sqrt(np.mean(
            [e**2 for e in all_errs['err_h'] + all_errs['err_w'] + all_errs['err_l']])))
        mae_a = float(np.degrees(np.mean(all_errs['err_a'])))
        print(sep)
        print(_row("ALL", n, mae_h, mae_w, mae_l, rmse, mae_a))

    print(sep)
    print(f"Total vehicle objects evaluated: {total}")
    if missing:
        print(f"  {missing} GT file(s) had no matching prediction.")
    if skipped:
        print(f"  {skipped} line(s)/file(s) skipped (format mismatch).")

    # signed bias: positive means model over-estimates
    print("\nDimension Bias (pred - GT)  [positive = over-estimate]")
    print(sep)
    print(f"{'Class':<10}  {'N':>5}  {'bias-h':>8}  {'bias-w':>8}  {'bias-l':>8}")
    print(sep)
    for cls in VEHICLES:
        r = records[cls]
        n = len(r['bias_h'])
        if n == 0:
            continue
        bh = float(np.mean(r['bias_h']))
        bw = float(np.mean(r['bias_w']))
        bl = float(np.mean(r['bias_l']))
        print(f"{cls:<10}  {n:>5}  {bh:>+8.3f}  {bw:>+8.3f}  {bl:>+8.3f}")
    print(sep)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate 3D bounding box predictions')
    parser.add_argument('--gt_dir',   default=GT_DIR)
    parser.add_argument('--pred_dir', default=PRED_DIR)
    args = parser.parse_args()
    evaluate(gt_dir=args.gt_dir, pred_dir=args.pred_dir)
