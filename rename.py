import cv2
import numpy as np
import os

img_dir = "inference/images"
pred_dir = "inference/preds"
out_dir = "overlays"

os.makedirs(out_dir, exist_ok=True)

COLORS = {
    1: (0, 255, 0),    # Enamel
    2: (255, 0, 0),    # Dentin
    3: (0, 0, 255),    # Pulp
}

alpha = 0.4  # overlay strength

for fname in os.listdir(pred_dir):

    if not fname.lower().endswith(".png"):
        continue

    pred_path = os.path.join(pred_dir, fname)
    img_path = os.path.join(img_dir, fname.replace(".png", "_0000.png"))

    if not os.path.exists(img_path):
        print(f"⚠️ Missing image for {fname}")
        continue

    img = cv2.imread(img_path)
    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)

    if img is None or pred is None:
        print(f"⚠️ Could not read {fname}")
        continue

    overlay = img.copy()

    for cls, color in COLORS.items():
        mask = pred == cls
        overlay[mask] = (
            (1 - alpha) * overlay[mask] +
            alpha * np.array(color, dtype=np.uint8)
        )

    overlay = overlay.astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, fname), overlay)

print("✅ Overlays generated successfully")
