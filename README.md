# Dental X-ray Segmentation using nnU-Net

This project performs multi-class semantic segmentation of dental radiographs into:
- Enamel
- Dentin
- Pulp

## Method
- Framework: nnU-Net v2 (2D)
- Model: U-Net variant (auto-configured)
- Metrics: Dice, IoU
- 
## Prediction
- nnUNetv2_predict -i inference/images -o inference/preds -d 1 -c 2d -f 0 --disable_tta

## Results
- Mean Dice: ~0.70
- Mean IoU: ~0.60

## Features
- Training with nnU-Net
- Inference pipeline
- Evaluation scripts
- Overlay visualization

## How to run
See scripts:
- rename.py (overlay)
- evaluation.py
- evaluate_iou.py
