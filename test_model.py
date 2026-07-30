from __future__ import annotations

import argparse
from pathlib import Path
from urllib.parse import urlparse

import requests
from ultralytics import YOLO

from shape_dataset import ROOT

DEFAULT_TEST_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/5/56/"
    "Circle_and_square_with_same_area_el.svg/960px-"
    "Circle_and_square_with_same_area_el.svg.png"
)
MODEL_PATH = ROOT / "best.pt"
TEST_IMAGES_DIR = ROOT / "test_images"
RESULT_PATH = ROOT / "prediction_result.jpg"


def is_url(value: str) -> bool:
    return urlparse(value).scheme in {"http", "https"}


def download_image(url: str) -> Path:
    TEST_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    response = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "HW16-shape-detector/1.0"},
    )
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "").lower()
    suffix = ".webp" if "webp" in content_type else ".png"
    target = TEST_IMAGES_DIR / f"internet_circle_and_square{suffix}"
    target.write_bytes(response.content)
    print(f"Internet test image downloaded to: {target}")
    return target


def resolve_source(source: str) -> Path:
    path = download_image(source) if is_url(source) else Path(source).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Test image not found: {path}")
    return path


def print_detections(result) -> None:
    if result.boxes is None or len(result.boxes) == 0:
        print("No circles or squares were detected.")
        return

    print("Detected objects:")
    for class_tensor, confidence_tensor in zip(result.boxes.cls, result.boxes.conf):
        class_id = int(class_tensor.item())
        confidence = float(confidence_tensor.item())
        print(f"  {result.names[class_id]}: {confidence:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the trained circle/square detector.")
    parser.add_argument(
        "--source",
        default=DEFAULT_TEST_URL,
        help="Local image path or an Internet image URL.",
    )
    parser.add_argument("--conf", type=float, default=0.20, help="Confidence threshold.")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError("best.pt not found. Run train_model.py first.")

    source_path = resolve_source(args.source)
    model = YOLO(str(MODEL_PATH))
    results = model.predict(source=str(source_path), imgsz=640, conf=args.conf, verbose=False)
    result = results[0]
    result.save(filename=str(RESULT_PATH))

    print_detections(result)
    print(f"Annotated result saved to: {RESULT_PATH}")
    print("Test image source: generated test image containing circles and squares.")


if __name__ == "__main__":
    main()
