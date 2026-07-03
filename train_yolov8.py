import argparse
import os
from pathlib import Path

from config import (
    DATA_YAML_PATH,
    DEFAULT_MODEL_CANDIDATES,
    PROJECT_DIR,
    TRAIN_BATCH,
    TRAIN_DEVICE,
    TRAIN_EPOCHS,
    TRAIN_IMGSZ,
    TRAIN_WORKERS,
)


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_DIR / ".ultralytics"))

from ultralytics import YOLO  # noqa: E402


def default_model():
    for candidate in DEFAULT_MODEL_CANDIDATES:
        if Path(candidate).exists():
            return str(candidate)
    return "yolov8s.pt"


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 for hyperspectral scratch detection.")
    parser.add_argument("--data", type=Path, default=DATA_YAML_PATH)
    parser.add_argument("--model", default=default_model())
    parser.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    parser.add_argument("--imgsz", type=int, default=TRAIN_IMGSZ)
    parser.add_argument("--batch", type=int, default=TRAIN_BATCH)
    parser.add_argument("--device", default=TRAIN_DEVICE)
    parser.add_argument("--workers", type=int, default=TRAIN_WORKERS)
    parser.add_argument("--project", type=Path, default=PROJECT_DIR / "runs" / "detect")
    parser.add_argument("--name", default="hsi_yolov8_scratch")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--hsv-h", type=float, default=0.0)
    parser.add_argument("--hsv-s", type=float, default=0.0)
    parser.add_argument("--hsv-v", type=float, default=0.0)
    parser.add_argument("--mosaic", type=float, default=0.2)
    parser.add_argument("--erasing", type=float, default=0.0)
    parser.add_argument("--translate", type=float, default=0.05)
    parser.add_argument("--scale", type=float, default=0.25)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {args.data}. Run build_yolo_dataset.py first.")

    data_path = args.data.resolve()
    project_path = args.project if args.project.is_absolute() else Path.cwd() / args.project
    project_path = project_path.resolve()

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(project_path),
        name=args.name,
        patience=args.patience,
        lr0=args.lr0,
        optimizer=args.optimizer,
        cos_lr=True,
        close_mosaic=10,
        single_cls=True,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        mosaic=args.mosaic,
        erasing=args.erasing,
        translate=args.translate,
        scale=args.scale,
        exist_ok=True,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
