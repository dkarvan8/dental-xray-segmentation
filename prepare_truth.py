import os
import cv2

src_dir = "ground_truth_img"
dst_dir = "ground_truth"

os.makedirs(dst_dir, exist_ok=True)

i = 0
for fname in sorted(os.listdir(src_dir)):
    if not fname.lower().endswith(".png"):
        continue

    img = cv2.imread(os.path.join(src_dir, fname), cv2.IMREAD_GRAYSCALE)

    new_name = f"RVG_{i:03d}.png"
    cv2.imwrite(os.path.join(dst_dir, new_name), img)

    i += 1

print("✅ Ground truth prepared")
