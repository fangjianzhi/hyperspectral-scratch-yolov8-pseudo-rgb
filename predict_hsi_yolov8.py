import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

from config import (
    BAND_SELECTION_PATH,
    DATA_ROOT,
    MANUAL_BANDS,
    OVERLAP,
    PATCH_SIZE,
    PROJECT_DIR,
    TRAIN_DEVICE,
    TRAIN_IMGSZ,
)
from build_yolo_dataset import make_positions, normalize_to_uint8, parse_band_list


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_DIR / ".ultralytics"))

from ultralytics import YOLO  # noqa: E402


def find_default_input():
    candidates = [
        DATA_ROOT / "val" / "sample_0.npy",
        DATA_ROOT / "train" / "sample_1.npy",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    for folder in (DATA_ROOT / "val", DATA_ROOT / "train"):
        files = sorted(folder.glob("*.npy"))
        if files:
            return files[0]
    return None


def find_default_weights():
    candidates = [
        PROJECT_DIR / "runs" / "detect" / "hsi_yolov8_scratch" / "weights" / "best.pt",
        PROJECT_DIR / "runs" / "detect" / "hsi_yolov8_scratch" / "weights" / "last.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    weights = sorted(
        (PROJECT_DIR / "runs").glob("**/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return weights[0] if weights else None


def resolve_path(path, extra_bases=None):
    if path is None:
        return None

    path = Path(path)
    if path.is_absolute():
        return path

    bases = [Path.cwd(), PROJECT_DIR, DATA_ROOT]
    if extra_bases:
        bases.extend(extra_bases)
    for base in bases:
        candidate = base / path
        if candidate.exists():
            return candidate
    return Path.cwd() / path


def load_bands():
    if BAND_SELECTION_PATH.exists():
        meta = json.loads(BAND_SELECTION_PATH.read_text(encoding="utf-8"))
        bands = meta.get("bands")
        if bands:
            return [int(v) for v in bands]
    return parse_band_list(MANUAL_BANDS)[:3]


def read_rgb_patch(cube, y, x, patch_size, bands):
    patch = np.asarray(cube[y : y + patch_size, x : x + patch_size, bands], dtype=np.float32)
    return normalize_to_uint8(patch)


def full_scene_rgb(cube, bands):
    image = np.asarray(cube[:, :, bands], dtype=np.float32)
    return normalize_to_uint8(image)


def box_area(det):
    return max(0.0, det["x2"] - det["x1"]) * max(0.0, det["y2"] - det["y1"])


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms_boxes(detections, iou_threshold):
    if not detections:
        return []

    boxes = np.array([[d["x1"], d["y1"], d["x2"], d["y2"]] for d in detections], dtype=np.float32)
    scores = np.array([d["confidence"] for d in detections], dtype=np.float32)
    areas = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[rest] - inter + 1e-6
        iou = inter / union
        order = rest[iou <= iou_threshold]

    return [detections[i] for i in keep]


def suppress_contained_boxes(detections, min_area_ratio=0.05, max_area_ratio=0.35):
    kept = []
    ordered = sorted(detections, key=lambda d: d["confidence"], reverse=True)

    for det in ordered:
        cx = (det["x1"] + det["x2"]) * 0.5
        cy = (det["y1"] + det["y2"]) * 0.5
        area = max(0.0, det["x2"] - det["x1"]) * max(0.0, det["y2"] - det["y1"])
        suppress = False
        for other in kept:
            other_area = max(0.0, other["x2"] - other["x1"]) * max(0.0, other["y2"] - other["y1"])
            if other_area <= 0:
                continue
            inside = other["x1"] <= cx <= other["x2"] and other["y1"] <= cy <= other["y2"]
            area_ratio = area / other_area
            if inside and min_area_ratio <= area_ratio <= max_area_ratio:
                suppress = True
                break
        if not suppress:
            kept.append(det)

    return sorted(kept, key=lambda d: d["confidence"], reverse=True)


def refine_small_boxes_with_edges(rgb, detections, max_size=55.0, max_conf=0.56):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    refined = []

    for det in detections:
        width = det["x2"] - det["x1"]
        height = det["y2"] - det["y1"]
        if width > max_size or height > max_size or det["confidence"] > max_conf:
            refined.append(det)
            continue

        new_box = refine_one_box(gray, det)
        updated = dict(det)
        if new_box is not None:
            updated["x1"], updated["y1"], updated["x2"], updated["y2"] = new_box
        refined.append(updated)

    return refined


def refine_one_box(gray, det, percentile=85, padding=4):
    h, w = gray.shape[:2]
    x1 = max(0, int(round(det["x1"])))
    y1 = max(0, int(round(det["y1"])))
    x2 = min(w, int(round(det["x2"])))
    y2 = min(h, int(round(det["y2"])))
    if x2 <= x1 or y2 <= y1:
        return None

    crop = gray[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    blur = cv2.GaussianBlur(crop, (3, 3), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    median_kernel = 15 if min(crop.shape[:2]) >= 15 else max(3, (min(crop.shape[:2]) // 2) * 2 + 1)
    median = cv2.medianBlur(crop, median_kernel)
    diff = np.abs(crop.astype(np.float32) - median.astype(np.float32))
    saliency = 0.7 * grad / (grad.max() + 1e-6) + 0.3 * diff / (diff.max() + 1e-6)

    mask = (saliency >= np.percentile(saliency, percentile)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((2, 2), np.uint8), iterations=1)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return None

    crop_cx = (crop.shape[1] - 1) * 0.5
    crop_cy = (crop.shape[0] - 1) * 0.5
    candidates = []
    for idx in range(1, count):
        cx, cy = centers[idx]
        lx, ly, lw, lh, area = stats[idx]
        if area < 4:
            continue
        elongation = max(lw / (lh + 1e-6), lh / (lw + 1e-6))
        distance = ((cx - crop_cx) ** 2 + (cy - crop_cy) ** 2) ** 0.5
        score = area * (1.0 + 0.1 * elongation) / (1.0 + 0.02 * distance)
        candidates.append((score, lx, ly, lw, lh))

    if not candidates:
        return None

    _, lx, ly, lw, lh = max(candidates, key=lambda item: item[0])
    rx1 = max(0, lx - padding)
    ry1 = max(0, ly - padding)
    rx2 = min(crop.shape[1], lx + lw + padding)
    ry2 = min(crop.shape[0], ly + lh + padding)
    old_area = max(1, (x2 - x1) * (y2 - y1))
    new_area = max(1, (rx2 - rx1) * (ry2 - ry1))
    area_ratio = new_area / old_area
    if area_ratio < 0.18 or area_ratio > 0.80:
        return None

    return [float(x1 + rx1), float(y1 + ry1), float(x1 + rx2), float(y1 + ry2)]


def build_darkline_saliency(gray):
    features = []
    for kernel_size in (9, 15, 25, 35):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        features.append(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel).astype(np.float32))

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    features.append(cv2.magnitude(gx, gy))

    saliency = np.zeros_like(gray, dtype=np.float32)
    for feature in features:
        scale = np.percentile(feature, 99.5) + 1e-6
        saliency += feature / scale
    return saliency / max(1, len(features))


def add_darkline_fallbacks(rgb, detections, max_candidates=1):
    if max_candidates <= 0:
        return detections

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    saliency = build_darkline_saliency(gray)
    threshold = np.percentile(saliency, 98.0)
    mask = (saliency >= threshold).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

    candidate_rows = []
    h, w = gray.shape[:2]
    existing_boxes = [[d["x1"], d["y1"], d["x2"], d["y2"]] for d in detections]

    for idx in range(1, count):
        x, y, bw, bh, area = stats[idx]
        if area < 250 or area > 2500:
            continue
        if bw < 15 or bh < 15 or bw > 120 or bh > 160:
            continue

        aspect = max(bw / (bh + 1e-6), bh / (bw + 1e-6))
        if aspect > 4.0 or (bw > 90 and bh < 30):
            continue

        pad = 8
        box = [
            float(max(0, x - pad)),
            float(max(0, y - pad)),
            float(min(w, x + bw + pad)),
            float(min(h, y + bh + pad)),
        ]
        if max((box_iou(box, other) for other in existing_boxes), default=0.0) >= 0.15:
            continue

        ax1 = max(0, int(box[0]) - 20)
        ay1 = max(0, int(box[1]) - 20)
        ax2 = min(w, int(box[2]) + 20)
        ay2 = min(h, int(box[3]) + 20)
        around = gray[ay1:ay2, ax1:ax2]
        if around.size == 0:
            continue

        # The fallback is meant for weak scratches on the bright material surface,
        # not fixture edges or dark background structures.
        if np.percentile(around, 10) < 150 or float((around < 80).mean()) > 0.08:
            continue

        component_mask = labels[y : y + bh, x : x + bw] == idx
        if not np.any(component_mask):
            continue

        component_saliency = saliency[y : y + bh, x : x + bw][component_mask]
        if float(component_saliency.mean()) < 0.35:
            continue

        roi = gray[y : y + bh, x : x + bw]
        dark_contrast = float(np.median(around) - np.percentile(roi[component_mask], 20))
        if dark_contrast < 10:
            continue

        score = float(component_saliency.mean() * np.log1p(area) * (1.0 + 0.03 * min(aspect, 4.0)))
        candidate_rows.append((score, box))

    if not candidate_rows:
        return detections

    recovered = []
    for score, box in sorted(candidate_rows, key=lambda item: item[0], reverse=True)[:max_candidates]:
        confidence = float(np.clip(0.18 + 0.05 * score, 0.26, 0.35))
        recovered.append(
            {
                "class_id": 0,
                "class_name": "scratch",
                "confidence": confidence,
                "x1": box[0],
                "y1": box[1],
                "x2": box[2],
                "y2": box[3],
            }
        )

    return sorted(detections + recovered, key=lambda d: d["confidence"], reverse=True)


def save_outputs(out_dir, stem, detections, rgb):
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{stem}_detections.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_id", "class_name", "confidence", "x1", "y1", "x2", "y2", "width", "height"],
        )
        writer.writeheader()
        for det in detections:
            row = dict(det)
            row["width"] = det["x2"] - det["x1"]
            row["height"] = det["y2"] - det["y1"]
            writer.writerow(row)

    h, w = rgb.shape[:2]
    txt_path = out_dir / f"{stem}_detections.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        for det in detections:
            cx = ((det["x1"] + det["x2"]) * 0.5) / w
            cy = ((det["y1"] + det["y2"]) * 0.5) / h
            bw = (det["x2"] - det["x1"]) / w
            bh = (det["y2"] - det["y1"]) / h
            f.write(f"{det['class_id']} {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f} {det['confidence']:.6f}\n")

    vis = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    for det in detections:
        p1 = (int(round(det["x1"])), int(round(det["y1"])))
        p2 = (int(round(det["x2"])), int(round(det["y2"])))
        cv2.rectangle(vis, p1, p2, (0, 0, 255), 2)
        label = f"{det['class_name']} {det['confidence']:.2f}"
        cv2.putText(vis, label, (p1[0], max(0, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    vis_path = out_dir / f"{stem}_vis.png"
    cv2.imwrite(str(vis_path), vis)
    return csv_path, txt_path, vis_path


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLOv8 detection on a full HSI cube.")
    parser.add_argument("--input", type=Path, default=find_default_input(), help="Path to a .npy HSI cube.")
    parser.add_argument("--weights", type=Path, default=find_default_weights(), help="Path to trained best.pt.")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "predictions")
    parser.add_argument("--patch-size", type=int, default=PATCH_SIZE)
    parser.add_argument("--overlap", type=float, default=OVERLAP)
    parser.add_argument("--imgsz", type=int, default=TRAIN_IMGSZ)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--merge-iou", type=float, default=0.4)
    parser.add_argument("--no-contained-suppression", action="store_true")
    parser.add_argument("--refine-small-boxes", dest="refine_small_boxes", action="store_true", default=True)
    parser.add_argument("--no-refine-small-boxes", dest="refine_small_boxes", action="store_false")
    parser.add_argument("--darkline-fallback", dest="darkline_fallback", action="store_true", default=True)
    parser.add_argument("--no-darkline-fallback", dest="darkline_fallback", action="store_false")
    parser.add_argument("--fallback-max-candidates", type=int, default=1)
    parser.add_argument("--device", default=TRAIN_DEVICE)
    return parser.parse_args()


def main():
    args = parse_args()
    args.input = resolve_path(args.input)
    args.weights = resolve_path(args.weights)
    args.out_dir = resolve_path(args.out_dir)

    if args.input is None or not args.input.exists():
        raise FileNotFoundError(
            "没有找到待预测的高光谱 .npy 文件。请传入参数，例如："
            r" --input D:\高光谱\室内划痕实验\npy_images\val\sample_0.npy"
        )
    if args.weights is None or not args.weights.exists():
        raise FileNotFoundError(
            "没有找到训练好的 YOLOv8 权重 best.pt。请先运行 train_yolov8.py，"
            "或传入参数，例如："
            r" --weights D:\高光谱\室内划痕实验\npy_images\hsi_yolov8\runs\detect\hsi_yolov8_scratch\weights\best.pt"
        )

    bands = load_bands()
    print(f"Input: {args.input}")
    print(f"Weights: {args.weights}")
    print(f"Output dir: {args.out_dir}")
    model = YOLO(str(args.weights))
    cube = np.load(args.input, mmap_mode="r")
    h, w, _ = cube.shape
    stride = max(1, int(round(args.patch_size * (1.0 - args.overlap))))

    detections = []
    ys = make_positions(h, args.patch_size, stride)
    xs = make_positions(w, args.patch_size, stride)

    for y in ys:
        for x in xs:
            rgb = read_rgb_patch(cube, y, x, args.patch_size, bands)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            results = model.predict(
                source=bgr,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                verbose=False,
            )
            result = results[0]
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].detach().cpu().numpy().tolist()
                confidence = float(box.conf[0].detach().cpu().item())
                class_id = int(box.cls[0].detach().cpu().item())
                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": "scratch",
                        "confidence": confidence,
                        "x1": max(0.0, min(float(x1 + x), float(w))),
                        "y1": max(0.0, min(float(y1 + y), float(h))),
                        "x2": max(0.0, min(float(x2 + x), float(w))),
                        "y2": max(0.0, min(float(y2 + y), float(h))),
                    }
                )

    detections = nms_boxes(detections, args.merge_iou)
    if not args.no_contained_suppression:
        detections = suppress_contained_boxes(detections)
    rgb = full_scene_rgb(cube, bands)
    if args.refine_small_boxes:
        detections = refine_small_boxes_with_edges(rgb, detections)
    if args.darkline_fallback:
        detections = add_darkline_fallbacks(rgb, detections, max_candidates=args.fallback_max_candidates)
    csv_path, txt_path, vis_path = save_outputs(args.out_dir, args.input.stem, detections, rgb)

    print(f"Bands: {bands}")
    print(f"Detections: {len(detections)}")
    print(f"CSV: {csv_path}")
    print(f"TXT: {txt_path}")
    print(f"VIS: {vis_path}")


if __name__ == "__main__":
    main()
