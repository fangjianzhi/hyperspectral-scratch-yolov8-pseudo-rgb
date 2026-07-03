import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import BAND_SELECTION_PATH, DATA_ROOT, MANUAL_BANDS, PROJECT_DIR, YOLO_DATASET_DIR
from build_yolo_dataset import normalize_to_uint8, parse_band_list


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def load_bands():
    if BAND_SELECTION_PATH.exists():
        meta = json.loads(BAND_SELECTION_PATH.read_text(encoding="utf-8"))
        bands = meta.get("bands")
        if bands:
            return [int(v) for v in bands]
    return parse_band_list(MANUAL_BANDS)[:3]


def full_scene_rgb(cube, bands):
    image = np.asarray(cube[:, :, bands], dtype=np.float32)
    return normalize_to_uint8(image)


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


def read_yolo_boxes(label_path, width, height):
    boxes = []
    if not label_path.exists():
        return boxes

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            _, cx, cy, bw, bh = map(float, parts[:5])
            x1 = (cx - bw * 0.5) * width
            y1 = (cy - bh * 0.5) * height
            x2 = (cx + bw * 0.5) * width
            y2 = (cy + bh * 0.5) * height
            boxes.append([x1, y1, x2, y2])
    return boxes


def crop_with_padding(image, box, padding=12):
    h, w = image.shape[:2]
    x1 = max(0, int(math.floor(box[0] - padding)))
    y1 = max(0, int(math.floor(box[1] - padding)))
    x2 = min(w, int(math.ceil(box[2] + padding)))
    y2 = min(h, int(math.ceil(box[3] + padding)))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def extract_features(crop):
    if crop is None or crop.size == 0:
        return None

    rgb = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gray = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    small = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).reshape(-1)

    stats = []
    for ch in range(3):
        plane = rgb[:, :, ch]
        stats.extend(
            [
                float(plane.mean()),
                float(plane.std()),
                float(np.percentile(plane, 10)),
                float(np.percentile(plane, 50)),
                float(np.percentile(plane, 90)),
            ]
        )

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    edges = cv2.Canny((gray * 255).astype(np.uint8), 45, 120)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    stats.extend(
        [
            float(grad.mean()),
            float(grad.std()),
            float(np.percentile(grad, 90)),
            float((edges > 0).mean()),
            float(lap.var()),
            float((gray < 0.25).mean()),
            float((gray > 0.85).mean()),
        ]
    )
    return np.concatenate([small, np.array(stats, dtype=np.float32)]).astype(np.float32)


def random_negative_box(width, height, ref_boxes, rng):
    if ref_boxes:
        ref = ref_boxes[int(rng.integers(0, len(ref_boxes)))]
        bw = max(18, int((ref[2] - ref[0]) * rng.uniform(0.8, 1.4)))
        bh = max(18, int((ref[3] - ref[1]) * rng.uniform(0.8, 1.4)))
    else:
        bw = int(rng.integers(32, 96))
        bh = int(rng.integers(32, 96))

    bw = min(bw, width - 1)
    bh = min(bh, height - 1)
    x1 = int(rng.integers(0, max(1, width - bw)))
    y1 = int(rng.integers(0, max(1, height - bh)))
    return [x1, y1, x1 + bw, y1 + bh]


def load_training_samples(dataset_dir, negatives_per_image, seed):
    rng = np.random.default_rng(seed)
    image_dir = dataset_dir / "images" / "train"
    label_dir = dataset_dir / "labels" / "train"
    features = []
    labels = []

    for image_path in sorted(image_dir.glob("*.png")):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        boxes = read_yolo_boxes(label_dir / f"{image_path.stem}.txt", w, h)

        for box in boxes:
            feature = extract_features(crop_with_padding(image, box))
            if feature is not None:
                features.append(feature)
                labels.append(1.0)

        target_negatives = max(negatives_per_image, len(boxes))
        found = 0
        attempts = 0
        while found < target_negatives and attempts < target_negatives * 50:
            attempts += 1
            neg_box = random_negative_box(w, h, boxes, rng)
            if any(box_iou(neg_box, box) > 0.02 for box in boxes):
                continue
            feature = extract_features(crop_with_padding(image, neg_box))
            if feature is None:
                continue
            features.append(feature)
            labels.append(0.0)
            found += 1

    if not features:
        raise RuntimeError(f"No SNGP training samples found in {dataset_dir}")

    return np.vstack(features).astype(np.float32), np.array(labels, dtype=np.float32)


def rff_transform(x, omega, bias):
    return np.sqrt(2.0 / omega.shape[1]) * np.cos(x @ omega + bias)


def fit_sngp(x, y, num_features, ridge, length_scale, seed):
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    x_std = (x - mean) / std

    rng = np.random.default_rng(seed)
    omega = rng.normal(0.0, 1.0 / length_scale, size=(x_std.shape[1], num_features)).astype(np.float32)
    bias = rng.uniform(0.0, 2.0 * np.pi, size=(num_features,)).astype(np.float32)
    phi = rff_transform(x_std, omega, bias).astype(np.float32)
    target = (y * 2.0 - 1.0).astype(np.float32)

    precision = phi.T @ phi + ridge * np.eye(num_features, dtype=np.float32)
    coef = np.linalg.solve(precision, phi.T @ target).astype(np.float32)
    covariance = np.linalg.inv(precision).astype(np.float32)
    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "omega": omega,
        "bias": bias,
        "coef": coef,
        "covariance": covariance,
        "ridge": np.array([ridge], dtype=np.float32),
        "length_scale": np.array([length_scale], dtype=np.float32),
    }


def predict_sngp(model, x):
    x_std = (x - model["mean"]) / model["std"]
    phi = rff_transform(x_std, model["omega"], model["bias"]).astype(np.float32)
    logits = phi @ model["coef"]
    variance = np.einsum("ij,jk,ik->i", phi, model["covariance"], phi)
    adjusted_logits = logits / np.sqrt(1.0 + np.pi * np.maximum(variance, 0.0) / 8.0)
    probability = sigmoid(adjusted_logits)
    entropy = -(
        probability * np.log(probability + 1e-9)
        + (1.0 - probability) * np.log(1.0 - probability + 1e-9)
    ) / np.log(2.0)
    variance_score = variance / (variance + 1.0)
    uncertainty = 0.55 * entropy + 0.45 * variance_score
    return probability, variance, entropy, uncertainty


def save_model(path, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **model)


def load_model(path):
    data = np.load(path)
    return {key: data[key] for key in data.files}


def load_prediction_rows(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(dict(row))
    return rows


def find_cube(stem):
    for folder in [DATA_ROOT / "val", DATA_ROOT / "train"]:
        path = folder / f"{stem}.npy"
        if path.exists():
            return path
    return None


def risk_level(uncertainty):
    if uncertainty >= 0.62:
        return "high"
    if uncertainty >= 0.45:
        return "medium"
    return "low"


def score_prediction_file(csv_path, model, out_dir, bands):
    stem = csv_path.name.replace("_detections.csv", "")
    cube_path = find_cube(stem)
    if cube_path is None:
        raise FileNotFoundError(f"Cannot find cube for prediction file: {csv_path}")

    cube = np.load(cube_path, mmap_mode="r")
    rgb = full_scene_rgb(cube, bands)
    rows = load_prediction_rows(csv_path)
    features = []

    for row in rows:
        box = [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
        feature = extract_features(crop_with_padding(rgb, box))
        if feature is None:
            feature = np.zeros(model["mean"].shape, dtype=np.float32)
        features.append(feature)

    if rows:
        x = np.vstack(features).astype(np.float32)
        probability, variance, entropy, uncertainty = predict_sngp(model, x)
    else:
        probability = variance = entropy = uncertainty = np.array([], dtype=np.float32)

    scored_rows = []
    for idx, row in enumerate(rows):
        scored = dict(row)
        scored["sngp_scratch_probability"] = f"{float(probability[idx]):.6f}"
        scored["sngp_variance"] = f"{float(variance[idx]):.6f}"
        scored["sngp_entropy"] = f"{float(entropy[idx]):.6f}"
        scored["sngp_uncertainty"] = f"{float(uncertainty[idx]):.6f}"
        scored["sngp_risk_level"] = risk_level(float(uncertainty[idx]))
        scored_rows.append(scored)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{stem}_detections_sngp.csv"
    fieldnames = list(scored_rows[0].keys()) if scored_rows else [
        "class_id",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "width",
        "height",
        "sngp_scratch_probability",
        "sngp_variance",
        "sngp_entropy",
        "sngp_uncertainty",
        "sngp_risk_level",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scored_rows)

    vis_path = out_dir / f"{stem}_sngp_uncertainty.png"
    draw_uncertainty_overlay(rgb, scored_rows, vis_path)
    return out_csv, vis_path, scored_rows


def draw_uncertainty_overlay(rgb, rows, out_path):
    image = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
    color_map = {
        "low": (0, 190, 0),
        "medium": (0, 180, 255),
        "high": (0, 0, 255),
    }

    for row in rows:
        box = [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
        risk = row["sngp_risk_level"]
        color = color_map.get(risk, (255, 255, 255))
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = (
            f"{risk} U={float(row['sngp_uncertainty']):.2f} "
            f"P={float(row['sngp_scratch_probability']):.2f}"
        )
        cv2.putText(image, label, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    cv2.imwrite(str(out_path), image)


def plot_training_diagnostics(x, y, model, out_dir):
    p, var, entropy, uncertainty = predict_sngp(model, x)
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4.5))
    plt.hist(uncertainty[y == 1], bins=15, alpha=0.7, label="scratch")
    plt.hist(uncertainty[y == 0], bins=15, alpha=0.7, label="background")
    plt.xlabel("SNGP uncertainty")
    plt.ylabel("Count")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "sngp_train_uncertainty_hist.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    plt.scatter(p, uncertainty, c=y, cmap="coolwarm", s=18, alpha=0.75)
    plt.xlabel("SNGP scratch probability")
    plt.ylabel("SNGP uncertainty")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "sngp_probability_uncertainty.png", dpi=180)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="SNGP-style uncertainty scoring for YOLOv8 detections.")
    parser.add_argument("--mode", choices=["fit", "score", "fit_score"], default="fit_score")
    parser.add_argument("--dataset", type=Path, default=YOLO_DATASET_DIR)
    parser.add_argument("--pred-dir", type=Path, default=PROJECT_DIR / "predictions")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "uncertainty")
    parser.add_argument("--model-path", type=Path, default=PROJECT_DIR / "uncertainty" / "sngp_rff_model.npz")
    parser.add_argument("--num-features", type=int, default=384)
    parser.add_argument("--ridge", type=float, default=2.0)
    parser.add_argument("--length-scale", type=float, default=2.0)
    parser.add_argument("--negatives-per-image", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bands = load_bands()

    if args.mode in {"fit", "fit_score"}:
        x, y = load_training_samples(args.dataset, args.negatives_per_image, args.seed)
        model = fit_sngp(x, y, args.num_features, args.ridge, args.length_scale, args.seed)
        save_model(args.model_path, model)
        plot_training_diagnostics(x, y, model, args.out_dir)

        with open(args.out_dir / "sngp_fit_summary.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "num_samples": int(len(y)),
                    "num_positive": int(y.sum()),
                    "num_negative": int(len(y) - y.sum()),
                    "num_features": args.num_features,
                    "ridge": args.ridge,
                    "length_scale": args.length_scale,
                    "bands": bands,
                },
                f,
                indent=2,
            )
    else:
        model = load_model(args.model_path)

    if args.mode in {"score", "fit_score"}:
        model = load_model(args.model_path)
        scored_files = []
        all_rows = []
        for csv_path in sorted(args.pred_dir.glob("*_detections.csv")):
            out_csv, vis_path, rows = score_prediction_file(csv_path, model, args.out_dir, bands)
            scored_files.append({"csv": str(out_csv), "vis": str(vis_path), "num_detections": len(rows)})
            all_rows.extend(rows)

        if all_rows:
            summary_path = args.out_dir / "sngp_detection_uncertainty_summary.csv"
            with open(summary_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["risk_level", "count", "mean_confidence", "mean_sngp_probability", "mean_uncertainty"],
                )
                writer.writeheader()
                for risk in ["low", "medium", "high"]:
                    rows = [r for r in all_rows if r["sngp_risk_level"] == risk]
                    if not rows:
                        writer.writerow(
                            {
                                "risk_level": risk,
                                "count": 0,
                                "mean_confidence": "",
                                "mean_sngp_probability": "",
                                "mean_uncertainty": "",
                            }
                        )
                        continue
                    writer.writerow(
                        {
                            "risk_level": risk,
                            "count": len(rows),
                            "mean_confidence": f"{np.mean([float(r['confidence']) for r in rows]):.6f}",
                            "mean_sngp_probability": f"{np.mean([float(r['sngp_scratch_probability']) for r in rows]):.6f}",
                            "mean_uncertainty": f"{np.mean([float(r['sngp_uncertainty']) for r in rows]):.6f}",
                        }
                    )

        with open(args.out_dir / "sngp_score_outputs.json", "w", encoding="utf-8") as f:
            json.dump(scored_files, f, indent=2, ensure_ascii=False)

    print(f"SNGP uncertainty complete: {args.out_dir}")


if __name__ == "__main__":
    main()

