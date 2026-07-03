import argparse
import csv
import html
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config import DATA_ROOT, PROJECT_DIR, VAL_JSON_DIR


COLORS = {
    "gt": (40, 210, 40),
    "tp": (255, 80, 30),
    "fp": (35, 35, 255),
    "fn": (0, 170, 255),
    "text_bg": (0, 0, 0),
    "white": (255, 255, 255),
}


def load_labelme_objects(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    objects = []
    for idx, shape in enumerate(data.get("shapes", [])):
        points = shape.get("points") or []
        if shape.get("shape_type") != "polygon" or len(points) < 3:
            continue

        pts = np.array(points, dtype=np.float32)
        x1, y1 = pts.min(axis=0).tolist()
        x2, y2 = pts.max(axis=0).tolist()
        objects.append(
            {
                "id": idx,
                "label": str(shape.get("label", idx)),
                "polygon": pts,
                "box": [float(x1), float(y1), float(x2), float(y2)],
            }
        )
    return objects


def load_predictions(csv_path):
    if not csv_path.exists():
        return []

    predictions = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            predictions.append(
                {
                    "id": idx,
                    "class_id": int(float(row.get("class_id", 0))),
                    "class_name": row.get("class_name", "scratch"),
                    "confidence": float(row["confidence"]),
                    "box": [
                        float(row["x1"]),
                        float(row["y1"]),
                        float(row["x2"]),
                        float(row["y2"]),
                    ],
                }
            )
    return predictions


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def match_predictions(predictions, ground_truths, iou_thr=0.5, conf_thr=0.0):
    filtered = [p for p in predictions if p["confidence"] >= conf_thr]
    filtered = sorted(filtered, key=lambda p: p["confidence"], reverse=True)

    matched_gt = set()
    rows = []
    tp = 0
    fp = 0

    for pred in filtered:
        best_gt = None
        best_iou = 0.0
        for gt in ground_truths:
            if gt["id"] in matched_gt:
                continue
            iou = box_iou(pred["box"], gt["box"])
            if iou > best_iou:
                best_iou = iou
                best_gt = gt

        if best_gt is not None and best_iou >= iou_thr:
            matched_gt.add(best_gt["id"])
            tp += 1
            rows.append(
                {
                    "status": "TP",
                    "pred_id": pred["id"],
                    "gt_id": best_gt["id"],
                    "gt_label": best_gt["label"],
                    "confidence": pred["confidence"],
                    "iou": best_iou,
                    "pred_box": pred["box"],
                    "gt_box": best_gt["box"],
                }
            )
        else:
            fp += 1
            rows.append(
                {
                    "status": "FP",
                    "pred_id": pred["id"],
                    "gt_id": "",
                    "gt_label": "",
                    "confidence": pred["confidence"],
                    "iou": best_iou,
                    "pred_box": pred["box"],
                    "gt_box": "",
                }
            )

    for gt in ground_truths:
        if gt["id"] not in matched_gt:
            rows.append(
                {
                    "status": "FN",
                    "pred_id": "",
                    "gt_id": gt["id"],
                    "gt_label": gt["label"],
                    "confidence": "",
                    "iou": 0.0,
                    "pred_box": "",
                    "gt_box": gt["box"],
                }
            )

    fn = len(ground_truths) - tp
    return rows, {"tp": tp, "fp": fp, "fn": fn, "num_pred": len(filtered), "num_gt": len(ground_truths)}


def metrics_from_counts(tp, fp, fn, tp_ious=None):
    tp_ious = tp_ious or []
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    mean_iou = float(np.mean(tp_ious)) if tp_ious else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "mean_iou_tp": mean_iou,
    }


def ap_at_iou(predictions, ground_truths, iou_thr):
    predictions = sorted(predictions, key=lambda p: p["confidence"], reverse=True)
    matched_gt = set()
    tp_flags = []
    fp_flags = []

    for pred in predictions:
        best_gt = None
        best_iou = 0.0
        for gt in ground_truths:
            if gt["id"] in matched_gt:
                continue
            iou = box_iou(pred["box"], gt["box"])
            if iou > best_iou:
                best_iou = iou
                best_gt = gt

        if best_gt is not None and best_iou >= iou_thr:
            matched_gt.add(best_gt["id"])
            tp_flags.append(1.0)
            fp_flags.append(0.0)
        else:
            tp_flags.append(0.0)
            fp_flags.append(1.0)

    if not ground_truths:
        return 0.0, [], []

    tp_cum = np.cumsum(tp_flags)
    fp_cum = np.cumsum(fp_flags)
    recall = tp_cum / len(ground_truths)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    changing = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[changing + 1] - mrec[changing]) * mpre[changing + 1]))
    return ap, precision.tolist(), recall.tolist()


def collect_dataset(args):
    items = []
    for json_path in sorted(args.gt_dir.glob("*.json")):
        stem = json_path.stem
        pred_path = args.pred_dir / f"{stem}_detections.csv"
        image_path = args.image_dir / f"{stem}.png"
        items.append(
            {
                "stem": stem,
                "json_path": json_path,
                "pred_path": pred_path,
                "image_path": image_path if image_path.exists() else None,
                "ground_truths": load_labelme_objects(json_path),
                "predictions": load_predictions(pred_path),
            }
        )
    return items


def flatten_items(items):
    ground_truths = []
    predictions = []
    for item_idx, item in enumerate(items):
        for gt in item["ground_truths"]:
            copied = dict(gt)
            copied["id"] = f"{item_idx}:{gt['id']}"
            copied["image"] = item["stem"]
            ground_truths.append(copied)
        for pred in item["predictions"]:
            copied = dict(pred)
            copied["id"] = f"{item_idx}:{pred['id']}"
            copied["image"] = item["stem"]
            predictions.append(copied)
    return predictions, ground_truths


def draw_text(image, text, org, scale=0.6, color=(255, 255, 255), thickness=1):
    x, y = org
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(image, (x, y - th - baseline - 4), (x + tw + 4, y + baseline + 2), COLORS["text_bg"], -1)
    cv2.putText(image, text, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_box(image, box, color, label, thickness=2):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    draw_text(image, label, (x1, max(18, y1 - 3)), scale=0.55, color=color, thickness=1)


def draw_polygon(image, polygon, color):
    pts = polygon.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [pts], isClosed=True, color=color, thickness=2)


def item_match_rows(item, iou_thr):
    rows, _ = match_predictions(item["predictions"], item["ground_truths"], iou_thr=iou_thr)
    return rows


def make_overlay(item, rows, metrics, out_path):
    if item["image_path"] is None:
        return None

    image = cv2.imread(str(item["image_path"]), cv2.IMREAD_COLOR)
    if image is None:
        return None

    pred_status = {}
    gt_status = {}
    for row in rows:
        if row["status"] == "TP":
            pred_status[row["pred_id"]] = row
            gt_status[row["gt_id"]] = row

    for gt in item["ground_truths"]:
        if gt["id"] in gt_status:
            draw_polygon(image, gt["polygon"], COLORS["gt"])
            draw_box(image, gt["box"], COLORS["gt"], f"GT {gt['label']}", thickness=1)
        else:
            draw_polygon(image, gt["polygon"], COLORS["fn"])
            draw_box(image, gt["box"], COLORS["fn"], f"FN GT {gt['label']}", thickness=2)

    for pred in item["predictions"]:
        if pred["id"] in pred_status:
            row = pred_status[pred["id"]]
            label = f"TP {pred['confidence']:.2f} IoU {row['iou']:.2f}"
            draw_box(image, pred["box"], COLORS["tp"], label, thickness=2)
        else:
            label = f"FP {pred['confidence']:.2f}"
            draw_box(image, pred["box"], COLORS["fp"], label, thickness=2)

    legend = [
        f"Precision {metrics['precision']:.3f}",
        f"Recall {metrics['recall']:.3f}",
        f"F1 {metrics['f1']:.3f}",
        f"Accuracy {metrics['accuracy']:.3f}",
    ]
    for idx, text in enumerate(legend):
        draw_text(image, text, (12, 28 + idx * 27), scale=0.65, color=COLORS["white"], thickness=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), image)
    return out_path


def make_object_gallery(item, rows, out_path, pad=45, crop_size=260):
    if item["image_path"] is None:
        return None

    image = cv2.imread(str(item["image_path"]), cv2.IMREAD_COLOR)
    if image is None:
        return None

    gt_best = {}
    for row in rows:
        if row["status"] == "TP":
            gt_best[row["gt_id"]] = row

    crops = []
    for gt in item["ground_truths"]:
        box = gt["box"]
        x1 = max(0, int(box[0] - pad))
        y1 = max(0, int(box[1] - pad))
        x2 = min(image.shape[1], int(box[2] + pad))
        y2 = min(image.shape[0], int(box[3] + pad))
        crop = image[y1:y2, x1:x2].copy()
        if crop.size == 0:
            continue

        local_gt = [box[0] - x1, box[1] - y1, box[2] - x1, box[3] - y1]
        row = gt_best.get(gt["id"])
        draw_box(crop, local_gt, COLORS["gt"], f"GT {gt['label']}", thickness=1)
        if row:
            pred = row["pred_box"]
            local_pred = [pred[0] - x1, pred[1] - y1, pred[2] - x1, pred[3] - y1]
            draw_box(crop, local_pred, COLORS["tp"], f"IoU {row['iou']:.2f} C {row['confidence']:.2f}", thickness=2)
        else:
            draw_text(crop, "FN", (8, 24), scale=0.7, color=COLORS["fn"], thickness=2)

        crop = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
        crops.append(crop)

    if not crops:
        return None

    cols = min(4, len(crops))
    rows_count = int(np.ceil(len(crops) / cols))
    canvas = np.full((rows_count * crop_size, cols * crop_size, 3), 245, dtype=np.uint8)
    for idx, crop in enumerate(crops):
        row = idx // cols
        col = idx % cols
        canvas[row * crop_size : (row + 1) * crop_size, col * crop_size : (col + 1) * crop_size] = crop

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def save_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def box_to_string(box):
    if box == "":
        return ""
    return ",".join(f"{float(v):.2f}" for v in box)


def make_threshold_metrics(predictions, ground_truths, iou_thr):
    thresholds = [round(v, 2) for v in np.arange(0.0, 1.001, 0.05)]
    rows = []
    for thr in thresholds:
        match_rows, counts = match_predictions(predictions, ground_truths, iou_thr=iou_thr, conf_thr=thr)
        tp_ious = [row["iou"] for row in match_rows if row["status"] == "TP"]
        metrics = metrics_from_counts(counts["tp"], counts["fp"], counts["fn"], tp_ious)
        rows.append(
            {
                "confidence_threshold": thr,
                "tp": counts["tp"],
                "fp": counts["fp"],
                "fn": counts["fn"],
                "num_pred": counts["num_pred"],
                **metrics,
            }
        )
    return rows


def plot_threshold_curves(rows, out_path):
    x = [r["confidence_threshold"] for r in rows]
    plt.figure(figsize=(9, 5))
    for key in ["precision", "recall", "f1", "accuracy"]:
        plt.plot(x, [r[key] for r in rows], marker="o", linewidth=2, label=key)
    plt.xlabel("Confidence threshold")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_hist(values, title, xlabel, out_path, bins=10):
    plt.figure(figsize=(7, 4.5))
    if values:
        plt.hist(values, bins=bins, color="#4778d8", edgecolor="white")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_metric_bars(metrics, out_path):
    keys = ["precision", "recall", "f1", "accuracy", "mean_iou_tp", "mAP50", "mAP50_95"]
    values = [metrics.get(k, 0.0) for k in keys]
    plt.figure(figsize=(9, 4.8))
    bars = plt.bar(keys, values, color=["#3b82f6", "#10b981", "#f59e0b", "#6366f1", "#ef4444", "#14b8a6", "#8b5cf6"])
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.xticks(rotation=20)
    plt.grid(True, axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def write_html_report(path, summary, image_paths, table_rows):
    def rel(p):
        return Path(p).name if p else ""

    rows_html = []
    for row in table_rows:
        rows_html.append(
            "<tr>"
            f"<td>{html.escape(str(row['image']))}</td>"
            f"<td>{html.escape(str(row['status']))}</td>"
            f"<td>{html.escape(str(row['gt_label']))}</td>"
            f"<td>{html.escape(str(row['confidence']))}</td>"
            f"<td>{html.escape(str(row['iou']))}</td>"
            "</tr>"
        )

    metric_items = "\n".join(
        f"<li><strong>{html.escape(k)}</strong>: {v:.4f}</li>"
        for k, v in summary.items()
        if isinstance(v, (float, int))
    )
    images = "\n".join(
        f'<section><h2>{html.escape(name)}</h2><img src="{html.escape(rel(path))}" /></section>'
        for name, path in image_paths.items()
        if path
    )

    content = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>YOLOv8 HSI Evaluation Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #1f2937; }}
    h1, h2 {{ margin-bottom: 8px; }}
    img {{ max-width: 100%; border: 1px solid #d1d5db; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
    th, td {{ border: 1px solid #d1d5db; padding: 6px 8px; font-size: 13px; }}
    th {{ background: #f3f4f6; }}
    section {{ margin: 26px 0; }}
  </style>
</head>
<body>
  <h1>YOLOv8 HSI Scratch Detection Evaluation</h1>
  <h2>Summary</h2>
  <ul>{metric_items}</ul>
  {images}
  <h2>Match Details</h2>
  <table>
    <thead><tr><th>Image</th><th>Status</th><th>GT Label</th><th>Confidence</th><th>IoU</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
</body>
</html>
"""
    path.write_text(content, encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 HSI detection predictions.")
    parser.add_argument("--pred-dir", type=Path, default=PROJECT_DIR / "predictions")
    parser.add_argument("--gt-dir", type=Path, default=VAL_JSON_DIR)
    parser.add_argument("--image-dir", type=Path, default=DATA_ROOT / "val_png")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "evaluation")
    parser.add_argument("--iou-thr", type=float, default=0.5)
    parser.add_argument("--conf-thr", type=float, default=0.0)
    return parser.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    items = collect_dataset(args)
    predictions, ground_truths = flatten_items(items)
    match_rows, counts = match_predictions(predictions, ground_truths, iou_thr=args.iou_thr, conf_thr=args.conf_thr)
    tp_ious = [row["iou"] for row in match_rows if row["status"] == "TP"]
    metrics = metrics_from_counts(counts["tp"], counts["fp"], counts["fn"], tp_ious)

    ap50, pr_precision, pr_recall = ap_at_iou(predictions, ground_truths, 0.5)
    ap_thresholds = [round(v, 2) for v in np.arange(0.5, 0.96, 0.05)]
    ap_values = [ap_at_iou(predictions, ground_truths, thr)[0] for thr in ap_thresholds]
    map50_95 = float(np.mean(ap_values)) if ap_values else 0.0

    summary = {
        "iou_threshold": args.iou_thr,
        "confidence_threshold": args.conf_thr,
        "num_images": len(items),
        "num_ground_truth": len(ground_truths),
        "num_predictions": len([p for p in predictions if p["confidence"] >= args.conf_thr]),
        "tp": counts["tp"],
        "fp": counts["fp"],
        "fn": counts["fn"],
        **metrics,
        "mAP50": ap50,
        "mAP50_95": map50_95,
    }

    (args.out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_csv(args.out_dir / "metrics_summary.csv", [summary], list(summary.keys()))

    export_match_rows = []
    for row in match_rows:
        export_match_rows.append(
            {
                "image": row.get("image", ""),
                "status": row["status"],
                "pred_id": row["pred_id"],
                "gt_id": row["gt_id"],
                "gt_label": row["gt_label"],
                "confidence": f"{row['confidence']:.6f}" if row["confidence"] != "" else "",
                "iou": f"{row['iou']:.6f}",
                "pred_box": box_to_string(row["pred_box"]),
                "gt_box": box_to_string(row["gt_box"]),
            }
        )

    # Preserve image name for the report.
    pred_to_image = {p["id"]: p.get("image", "") for p in predictions}
    gt_to_image = {g["id"]: g.get("image", "") for g in ground_truths}
    for row, exported in zip(match_rows, export_match_rows):
        exported["image"] = pred_to_image.get(row["pred_id"], gt_to_image.get(row["gt_id"], ""))

    save_csv(
        args.out_dir / "match_details.csv",
        export_match_rows,
        ["image", "status", "pred_id", "gt_id", "gt_label", "confidence", "iou", "pred_box", "gt_box"],
    )

    threshold_rows = make_threshold_metrics(predictions, ground_truths, args.iou_thr)
    save_csv(
        args.out_dir / "threshold_metrics.csv",
        threshold_rows,
        [
            "confidence_threshold",
            "tp",
            "fp",
            "fn",
            "num_pred",
            "precision",
            "recall",
            "f1",
            "accuracy",
            "mean_iou_tp",
        ],
    )

    curve_path = args.out_dir / "confidence_threshold_curves.png"
    iou_hist_path = args.out_dir / "iou_histogram.png"
    conf_hist_path = args.out_dir / "confidence_histogram.png"
    metric_bar_path = args.out_dir / "metric_bars.png"
    plot_threshold_curves(threshold_rows, curve_path)
    plot_hist(tp_ious, "Matched TP IoU Distribution", "IoU", iou_hist_path, bins=8)
    plot_hist([p["confidence"] for p in predictions], "Prediction Confidence Distribution", "Confidence", conf_hist_path, bins=8)
    plot_metric_bars(summary, metric_bar_path)

    overlay_paths = {}
    gallery_paths = {}
    for item in items:
        item_rows = item_match_rows(item, args.iou_thr)
        item_counts = {
            "tp": sum(1 for row in item_rows if row["status"] == "TP"),
            "fp": sum(1 for row in item_rows if row["status"] == "FP"),
            "fn": sum(1 for row in item_rows if row["status"] == "FN"),
        }
        item_metrics = metrics_from_counts(
            item_counts["tp"],
            item_counts["fp"],
            item_counts["fn"],
            [row["iou"] for row in item_rows if row["status"] == "TP"],
        )
        overlay_paths[item["stem"]] = make_overlay(
            item,
            item_rows,
            item_metrics,
            args.out_dir / f"{item['stem']}_overlay_gt_pred.png",
        )
        gallery_paths[item["stem"]] = make_object_gallery(
            item,
            item_rows,
            args.out_dir / f"{item['stem']}_object_gallery.png",
        )

    report_images = {
        "Metric Bars": metric_bar_path,
        "Confidence Threshold Curves": curve_path,
        "IoU Histogram": iou_hist_path,
        "Confidence Histogram": conf_hist_path,
    }
    for stem, path in overlay_paths.items():
        report_images[f"{stem} GT and Prediction Overlay"] = path
    for stem, path in gallery_paths.items():
        report_images[f"{stem} Object Gallery"] = path

    write_html_report(args.out_dir / "evaluation_report.html", summary, report_images, export_match_rows)

    print("Evaluation complete")
    print(f"Output dir: {args.out_dir}")
    print(
        "Summary: "
        f"TP={summary['tp']} FP={summary['fp']} FN={summary['fn']} "
        f"Precision={summary['precision']:.4f} Recall={summary['recall']:.4f} "
        f"F1={summary['f1']:.4f} Accuracy={summary['accuracy']:.4f} "
        f"mAP50={summary['mAP50']:.4f} mAP50-95={summary['mAP50_95']:.4f}"
    )


if __name__ == "__main__":
    main()

