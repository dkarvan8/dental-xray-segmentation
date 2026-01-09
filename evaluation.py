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

dice_scores = {c: [] for c in classes}

def dice_coef(pred, gt):
    intersection = np.sum((pred == 1) & (gt == 1))
    union = np.sum(pred == 1) + np.sum(gt == 1)
    if union == 0:
        return 1.0  # both empty
    return 2 * intersection / union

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

        d = dice_coef(pred_bin, gt_bin)
        dice_scores[cls].append(d)

# Print results
print("\n📊 Dice Scores:")
mean_dice = []

for cls, name in classes.items():
    avg = np.mean(dice_scores[cls])
    mean_dice.append(avg)
    print(f"{name}: {avg:.4f}")

print(f"\n🔥 Mean Dice: {np.mean(mean_dice):.4f}")
