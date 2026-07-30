from __future__ import annotations

import shutil
from pathlib import Path

from ultralytics import YOLO

from shape_dataset import DATASET_ROOT, DATA_YAML, ROOT, write_data_yaml

MODEL_NAME = "yolov8n.pt"
RUN_NAME = "hw16_shapes"
RUNS_ROOT = ROOT / "runs" / "detect"
FINAL_MODEL = ROOT / "best.pt"


def ensure_dataset_exists() -> None:
    train_images = DATASET_ROOT / "images" / "train"
    val_images = DATASET_ROOT / "images" / "val"
    if not train_images.exists() or not val_images.exists():
        raise FileNotFoundError(
            "Dataset not found. Run shape_dataset.py before starting training."
        )


def main() -> None:
    ensure_dataset_exists()
    write_data_yaml(DATASET_ROOT)

    model = YOLO(MODEL_NAME)
    model.train(
        data=str(DATA_YAML),
        epochs=100,
        imgsz=320,
        batch=8,
        workers=0,  # Reliable on Windows/PyCharm.
        seed=42,
        patience=25,
        project=str(RUNS_ROOT),
        name=RUN_NAME,
        exist_ok=True,
    )

    trained_model = RUNS_ROOT / RUN_NAME / "weights" / "best.pt"
    if not trained_model.exists():
        raise FileNotFoundError(f"Training finished, but {trained_model} was not created.")

    shutil.copy2(trained_model, FINAL_MODEL)
    print(f"Best model copied to: {FINAL_MODEL}")

    # Validate the final weights on the six validation images.
    validator = YOLO(str(FINAL_MODEL))
    validator.val(data=str(DATA_YAML), imgsz=320, workers=0)


if __name__ == "__main__":
    main()
