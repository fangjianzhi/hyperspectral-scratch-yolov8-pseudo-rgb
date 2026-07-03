# Hyperspectral Scratch Detection with YOLOv8 (Pseudo-RGB Input)

This repository is the **pseudo-RGB input version** of the hyperspectral scratch
detection project. It selects three informative bands from each hyperspectral
cube, maps them to a three-channel image, and then trains and predicts with
Ultralytics YOLOv8.

It should not be confused with the companion **direct-HSI input version**, in
which all 462 spectral bands are fed directly into a modified YOLOv8 network.

The pipeline is intentionally different from the older reference project:

- It reads the current full-size cubes: `train/*.npy` and `val/*.npy`.
- It reads LabelMe polygons from `train_json` and `val_json`.
- It uses one class only: `scratch`.
- It selects 3 useful hyperspectral bands from the train masks by default.
- It tiles each full scene into overlapping patches so small scratches are not
  shrunk too aggressively during YOLO training.

## 1. Build YOLO Dataset

```powershell
cd D:\高光谱\室内划痕实验\npy_images
C:\Users\liuxu\anaconda3\envs\pytorch\python.exe .\hsi_yolov8\build_yolo_dataset.py
```

This creates:

- `hsi_yolov8/dataset/images/train`
- `hsi_yolov8/dataset/images/val`
- `hsi_yolov8/dataset/labels/train`
- `hsi_yolov8/dataset/labels/val`
- `hsi_yolov8/dataset/dataset.yaml`
- `hsi_yolov8/band_selection.json`

## 2. Train YOLOv8

```powershell
C:\Users\liuxu\anaconda3\envs\pytorch\python.exe .\hsi_yolov8\train_yolov8.py --model D:\高光谱\室内划痕实验\pythonProject\pythonProject\yolov8s.pt
```

If GPU memory is tight, use `--model ...\yolov8n.pt --batch 4`.

## 3. Predict A Full Hyperspectral Cube

```powershell
C:\Users\liuxu\anaconda3\envs\pytorch\python.exe .\hsi_yolov8\predict_hsi_yolov8.py --input .\val\sample_0.npy --weights .\hsi_yolov8\runs\detect\hsi_yolov8_scratch\weights\best.pt
```

Prediction enables three post-processing steps by default:

- contained-box suppression, which removes small duplicate boxes inside a larger high-confidence detection;
- small-box edge refinement, which tightens low-confidence small boxes around high-contrast scratch edges.
- dark-line fallback recovery, which adds the strongest missed weak dark scratch candidate on the bright material surface.

Disable them only for ablation:

```powershell
C:\Users\liuxu\anaconda3\envs\pytorch\python.exe .\hsi_yolov8\predict_hsi_yolov8.py --no-contained-suppression --no-refine-small-boxes --no-darkline-fallback
```

The prediction script saves:

- `hsi_yolov8/predictions/<sample>_detections.csv`
- `hsi_yolov8/predictions/<sample>_detections.txt`
- `hsi_yolov8/predictions/<sample>_vis.png`

## 4. Evaluate And Visualize Results

```powershell
C:\Users\liuxu\anaconda3\envs\pytorch\python.exe .\hsi_yolov8\evaluate_yolov8_results.py
```

This evaluates `hsi_yolov8/predictions` against `val_json` and creates:

- `hsi_yolov8/evaluation/metrics_summary.csv`
- `hsi_yolov8/evaluation/match_details.csv`
- `hsi_yolov8/evaluation/threshold_metrics.csv`
- `hsi_yolov8/evaluation/evaluation_report.html`
- visual charts for precision, recall, F1, accuracy, IoU, confidence, and GT/prediction overlays.

Current `sample_0` validation result with the default post-processing is:

- TP = 8, FP = 0, FN = 0
- Precision = 1.000
- Recall = 1.000
- F1 = 1.000
- Accuracy = 1.000
- mAP50 = 1.000

## 5. SNGP-Style Uncertainty

```powershell
C:\Users\liuxu\anaconda3\envs\pytorch\python.exe .\hsi_yolov8\sngp_uncertainty.py --mode fit_score
```

This trains a random Fourier feature Gaussian-process head on YOLO crop features
and scores each detection with:

- `sngp_scratch_probability`
- `sngp_variance`
- `sngp_entropy`
- `sngp_uncertainty`
- `sngp_risk_level`

Outputs are written to `hsi_yolov8/uncertainty`.
