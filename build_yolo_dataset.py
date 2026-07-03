import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from config import (
    BAND_MODE,
    BAND_SELECTION_PATH,
    CLASS_NAMES,
    DATA_YAML_PATH,
    IMAGE_EXT,
    KEEP_EMPTY_RATIO,
    MANUAL_BANDS,
    MIN_BAND_GAP,
    MIN_BOX_SIZE,
    MIN_POLYGON_AREA,
    NC,
    NUM_OUTPUT_BANDS,
    OVERLAP,
    PATCH_SIZE,
    RANDOM_SEED,
    SAMPLES_PER_IMAGE,
    TRAIN_JSON_DIR,
    TRAIN_MASK_DIR,
    TRAIN_NPY_DIR,
    VAL_JSON_DIR,
    VAL_NPY_DIR,
    YOLO_DATASET_DIR,
)


def parse_band_list(value):
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return [int(v.strip()) for v in str(value).split(",") if v.strip()]


def load_labelme_polygons(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    polygons = []
    for shape in data.get("shapes", []):
        points = shape.get("points") or []
        if shape.get("shape_type") != "polygon" or len(points) < 3:
            continue
        polygons.append([(float(x), float(y)) for x, y in points])
    return polygons


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    acc = 0.0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        acc += x1 * y2 - x2 * y1
    return abs(acc) * 0.5


def clip_polygon_to_rect(points, left, top, right, bottom):
    def clip_edge(poly, inside, intersect):
        if not poly:
            return []

        output = []
        prev = poly[-1]
        prev_inside = inside(prev)
        for curr in poly:
            curr_inside = inside(curr)
            if curr_inside:
                if not prev_inside:
                    output.append(intersect(prev, curr))
                output.append(curr)
            elif prev_inside:
                output.append(intersect(prev, curr))
            prev, prev_inside = curr, curr_inside
        return output

    def intersect_vertical(a, b, x):
        ax, ay = a
        bx, by = b
        if abs(bx - ax) < 1e-9:
            return (x, ay)
        t = (x - ax) / (bx - ax)
        return (x, ay + t * (by - ay))

    def intersect_horizontal(a, b, y):
        ax, ay = a
        bx, by = b
        if abs(by - ay) < 1e-9:
            return (ax, y)
        t = (y - ay) / (by - ay)
        return (ax + t * (bx - ax), y)

    poly = list(points)
    poly = clip_edge(poly, lambda p: p[0] >= left, lambda a, b: intersect_vertical(a, b, left))
    poly = clip_edge(poly, lambda p: p[0] <= right, lambda a, b: intersect_vertical(a, b, right))
    poly = clip_edge(poly, lambda p: p[1] >= top, lambda a, b: intersect_horizontal(a, b, top))
    poly = clip_edge(poly, lambda p: p[1] <= bottom, lambda a, b: intersect_horizontal(a, b, bottom))
    return poly


def make_positions(length, patch_size, stride):
    if length <= patch_size:
        return [0]

    positions = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def normalize_to_uint8(patch):
    patch = patch.astype(np.float32, copy=False)
    out = np.empty(patch.shape, dtype=np.uint8)
    for channel in range(patch.shape[2]):
        plane = patch[:, :, channel]
        lo, hi = np.percentile(plane, [1, 99])
        scaled = (plane - lo) / (hi - lo + 1e-6)
        out[:, :, channel] = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    return out


def read_rgb_patch(cube, y, x, patch_size, bands):
    patch = np.asarray(cube[y : y + patch_size, x : x + patch_size, bands], dtype=np.float32)
    return normalize_to_uint8(patch)


def save_rgb(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError(f"Failed to write image: {path}")


def sample_spectra(cube, mask, max_pixels, rng):
    ys_pos, xs_pos = np.where(mask > 0)
    ys_neg, xs_neg = np.where(mask == 0)
    if len(ys_pos) == 0 or len(ys_neg) == 0:
        return None, None

    n_pos = min(max_pixels, len(ys_pos))
    n_neg = min(max_pixels, len(ys_neg))
    pos_idx = rng.choice(len(ys_pos), size=n_pos, replace=False)
    neg_idx = rng.choice(len(ys_neg), size=n_neg, replace=False)

    pos = np.asarray(cube[ys_pos[pos_idx], xs_pos[pos_idx], :], dtype=np.float32)
    neg = np.asarray(cube[ys_neg[neg_idx], xs_neg[neg_idx], :], dtype=np.float32)
    return pos, neg


def select_bands(train_dir, mask_dir, manual_bands, mode, num_bands, min_gap, samples_per_image, seed):
    manual_bands = parse_band_list(manual_bands)
    if mode == "manual":
        return manual_bands[:num_bands], {"mode": "manual", "bands": manual_bands[:num_bands]}

    rng = np.random.default_rng(seed)
    pos_chunks = []
    neg_chunks = []

    for npy_path in sorted(train_dir.glob("*.npy")):
        mask_path = mask_dir / f"{npy_path.stem}.png"
        if not mask_path.exists():
            continue
        cube = np.load(npy_path, mmap_mode="r")
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        pos, neg = sample_spectra(cube, mask, samples_per_image, rng)
        if pos is not None and neg is not None:
            pos_chunks.append(pos)
            neg_chunks.append(neg)

    if not pos_chunks or not neg_chunks:
        return manual_bands[:num_bands], {
            "mode": "fallback_manual",
            "bands": manual_bands[:num_bands],
            "reason": "No valid mask samples found.",
        }

    pos = np.vstack(pos_chunks)
    neg = np.vstack(neg_chunks)
    mean_diff = pos.mean(axis=0) - neg.mean(axis=0)
    score = (mean_diff * mean_diff) / (pos.var(axis=0) + neg.var(axis=0) + 1e-6)
    order = np.argsort(score)[::-1]

    selected = []
    for band in order:
        band = int(band)
        if all(abs(band - prev) >= min_gap for prev in selected):
            selected.append(band)
        if len(selected) == num_bands:
            break

    if len(selected) < num_bands:
        for band in order:
            band = int(band)
            if band not in selected:
                selected.append(band)
            if len(selected) == num_bands:
                break

    top = [{"band": int(i), "score": float(score[i])} for i in order[:30]]
    return selected, {
        "mode": "auto_fisher",
        "bands": selected,
        "num_pos_pixels_sampled": int(pos.shape[0]),
        "num_neg_pixels_sampled": int(neg.shape[0]),
        "top_bands": top,
    }


def labels_for_tile(polygons, x0, y0, patch_size, min_box_size, min_area):
    labels = []
    left, top = float(x0), float(y0)
    right, bottom = float(x0 + patch_size), float(y0 + patch_size)

    for polygon in polygons:
        clipped = clip_polygon_to_rect(polygon, left, top, right, bottom)
        if polygon_area(clipped) < min_area:
            continue

        xs = [p[0] for p in clipped]
        ys = [p[1] for p in clipped]
        bx1 = max(min(xs), left)
        by1 = max(min(ys), top)
        bx2 = min(max(xs), right)
        by2 = min(max(ys), bottom)
        bw = bx2 - bx1
        bh = by2 - by1
        if bw < min_box_size or bh < min_box_size:
            continue

        cx = ((bx1 + bx2) * 0.5 - x0) / patch_size
        cy = ((by1 + by2) * 0.5 - y0) / patch_size
        nw = bw / patch_size
        nh = bh / patch_size
        labels.append((0, cx, cy, nw, nh))

    return labels


def write_label_file(path, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for cls, cx, cy, w, h in labels:
            f.write(f"{cls} {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}\n")


def process_split(split, npy_dir, json_dir, out_dir, bands, args, rng):
    image_out = out_dir / "images" / split
    label_out = out_dir / "labels" / split
    if not args.dry_run:
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)

    summary = {"split": split, "images": 0, "labels": 0, "positive_tiles": 0, "empty_tiles": 0}
    stride = max(1, int(round(args.patch_size * (1.0 - args.overlap))))

    for npy_path in sorted(npy_dir.glob("*.npy")):
        json_path = json_dir / f"{npy_path.stem}.json"
        if not json_path.exists():
            print(f"[WARN] Missing annotation: {json_path}")
            continue

        cube = np.load(npy_path, mmap_mode="r")
        h, w, _ = cube.shape
        polygons = load_labelme_polygons(json_path)
        ys = make_positions(h, args.patch_size, stride)
        xs = make_positions(w, args.patch_size, stride)

        for y in ys:
            for x in xs:
                labels = labels_for_tile(
                    polygons,
                    x,
                    y,
                    args.patch_size,
                    args.min_box_size,
                    args.min_polygon_area,
                )
                keep_empty = bool(labels) or rng.random() < args.keep_empty_ratio
                if not keep_empty:
                    continue

                name = f"{npy_path.stem}_y{y:04d}_x{x:04d}{args.image_ext}"
                image_path = image_out / name
                label_path = label_out / f"{Path(name).stem}.txt"

                if not args.dry_run:
                    rgb = read_rgb_patch(cube, y, x, args.patch_size, bands)
                    save_rgb(image_path, rgb)
                    write_label_file(label_path, labels)

                summary["images"] += 1
                summary["labels"] += len(labels)
                if labels:
                    summary["positive_tiles"] += 1
                else:
                    summary["empty_tiles"] += 1

    return summary


def write_dataset_yaml(dataset_dir):
    dataset_posix = dataset_dir.resolve().as_posix()
    names = "\n".join(f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES))
    text = (
        f"path: {dataset_posix}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {NC}\n"
        "names:\n"
        f"{names}\n"
    )
    yaml_path = dataset_dir / "dataset.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(text, encoding="utf-8")
    return yaml_path


def parse_args():
    parser = argparse.ArgumentParser(description="Build a YOLOv8 detection dataset from HSI cubes.")
    parser.add_argument("--out", type=Path, default=YOLO_DATASET_DIR)
    parser.add_argument("--patch-size", type=int, default=PATCH_SIZE)
    parser.add_argument("--overlap", type=float, default=OVERLAP)
    parser.add_argument("--band-mode", choices=["auto", "manual"], default=BAND_MODE)
    parser.add_argument("--manual-bands", default=",".join(map(str, MANUAL_BANDS)))
    parser.add_argument("--num-bands", type=int, default=NUM_OUTPUT_BANDS)
    parser.add_argument("--min-band-gap", type=int, default=MIN_BAND_GAP)
    parser.add_argument("--samples-per-image", type=int, default=SAMPLES_PER_IMAGE)
    parser.add_argument("--keep-empty-ratio", type=float, default=KEEP_EMPTY_RATIO)
    parser.add_argument("--min-box-size", type=float, default=MIN_BOX_SIZE)
    parser.add_argument("--min-polygon-area", type=float, default=MIN_POLYGON_AREA)
    parser.add_argument("--image-ext", default=IMAGE_EXT)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--clean", action="store_true", help="Remove the output dataset before rebuilding.")
    parser.add_argument("--dry-run", action="store_true", help="Scan and print counts without writing images.")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    rng = random.Random(args.seed)

    if args.clean and args.out.exists() and not args.dry_run:
        shutil.rmtree(args.out)

    bands, band_meta = select_bands(
        TRAIN_NPY_DIR,
        TRAIN_MASK_DIR,
        args.manual_bands,
        args.band_mode,
        args.num_bands,
        args.min_band_gap,
        args.samples_per_image,
        args.seed,
    )
    band_meta["patch_size"] = args.patch_size
    band_meta["overlap"] = args.overlap

    if not args.dry_run:
        BAND_SELECTION_PATH.write_text(json.dumps(band_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[Bands] {bands}")
    train_summary = process_split("train", TRAIN_NPY_DIR, TRAIN_JSON_DIR, args.out, bands, args, rng)
    val_summary = process_split("val", VAL_NPY_DIR, VAL_JSON_DIR, args.out, bands, args, rng)

    yaml_path = None
    if not args.dry_run:
        yaml_path = write_dataset_yaml(args.out)

    print("[Summary]")
    for item in (train_summary, val_summary):
        print(
            f"  {item['split']}: images={item['images']} "
            f"positive_tiles={item['positive_tiles']} empty_tiles={item['empty_tiles']} "
            f"labels={item['labels']}"
        )
    if not args.dry_run:
        print(f"[OK] Dataset YAML: {yaml_path}")
        print(f"[OK] Band metadata: {BAND_SELECTION_PATH}")


if __name__ == "__main__":
    main()
