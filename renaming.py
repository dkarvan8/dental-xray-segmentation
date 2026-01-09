import os
import cv2

img_dir = "ground_truth"

for i, fname in enumerate(os.listdir(img_dir)):
    if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    old_path = os.path.join(img_dir, fname)
    img = cv2.imread(old_path, cv2.IMREAD_GRAYSCALE)

    new_name = f"RVG_{i:03d}_0000.png"
    new_path = os.path.join(img_dir, new_name)

    cv2.imwrite(new_path, img)
    os.remove(old_path)

print("✅ Images renamed to nnU-Net format")
