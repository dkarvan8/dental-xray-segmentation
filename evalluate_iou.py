import os
import cv2
import numpy as np

gt_dir = "ground_truth"
pred_dir = "inference/preds"

classes = {
    1: "Enamel",
    2: "Dentin",
    3: "Pulp"
}

iou_scores = {c: [] for c in classes}

def iou_coef(pred, gt):
    intersection = np.sum((pred == 1) & (gt == 1))
    union = np.sum((pred == 1) | (gt == 1))
    if union == 0:
        return 1.0
    return intersection / union

for fname in os.listdir(pred_dir):
    if not fname.endswith(".png"):
        continue

    pred = cv2.imread(os.path.join(pred_dir, fname), 0)
    gt = cv2.imread(os.path.join(gt_dir, fname), 0)

    if pred is None or gt is None:
        print(f"Skipping {fname}")
        continue

    for cls in classes:
        pred_bin = (pred == cls).astype(np.uint8)
        gt_bin = (gt == cls).astype(np.uint8)

        iou = iou_coef(pred_bin, gt_bin)
        iou_scores[cls].append(iou)

print("\n📊 IoU Scores:")

mean_iou = []

for cls, name in classes.items():
    avg = np.mean(iou_scores[cls])
    mean_iou.append(avg)
    print(f"{name}: {avg:.4f}")

print(f"\n🔥 Mean IoU: {np.mean(mean_iou):.4f}")
