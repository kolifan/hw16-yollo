from __future__ import annotations

import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "dataset"
DATA_YAML = ROOT / "data.yaml"
IMAGE_SIZE = 320
CLASS_NAMES = {0: "circle", 1: "square"}
ShapeName = Literal["circle", "square"]


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates."""

    left: int
    top: int
    right: int
    bottom: int

    def to_yolo(self, image_width: int, image_height: int) -> tuple[float, float, float, float]:
        """Convert pixel coordinates to normalized YOLO (x_center, y_center, width, height)."""
        box_width = self.right - self.left
        box_height = self.bottom - self.top
        x_center = self.left + box_width / 2
        y_center = self.top + box_height / 2
        return (
            x_center / image_width,
            y_center / image_height,
            box_width / image_width,
            box_height / image_height,
        )


def prepare_directories(clean: bool = True) -> None:
    """Create the standard YOLO train/validation directory structure."""
    if clean and DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)

    for split in ("train", "val"):
        (DATASET_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)


def random_contrasting_colors(rng: random.Random) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return a light background and a clearly darker shape color."""
    background = tuple(rng.randint(225, 255) for _ in range(3))
    shape = tuple(rng.randint(0, 165) for _ in range(3))
    return background, shape


def create_shape(rng: random.Random, shape_name: ShapeName) -> tuple[Image.Image, BoundingBox]:
    """Create one randomized image and return its exact object bounding box."""
    background, shape_color = random_contrasting_colors(rng)
    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), background)
    draw = ImageDraw.Draw(image)

    minimum_size = 55
    maximum_size = 185
    object_size = rng.randint(minimum_size, maximum_size)
    left = rng.randint(8, IMAGE_SIZE - object_size - 8)
    top = rng.randint(8, IMAGE_SIZE - object_size - 8)
    right = left + object_size
    bottom = top + object_size
    box = BoundingBox(left, top, right, bottom)

    # Some images contain filled shapes, others contain outlines. This gives
    # the tiny dataset a little more visual variety without duplicating code.
    filled = rng.random() < 0.7
    thickness = rng.randint(3, 10)
    drawing_options = {"fill": shape_color} if filled else {"outline": shape_color, "width": thickness}

    drawing_box = (left, top, right - 1, bottom - 1)
    if shape_name == "circle":
        draw.ellipse(drawing_box, **drawing_options)
    elif shape_name == "square":
        draw.rectangle(drawing_box, **drawing_options)
    else:
        raise ValueError(f"Unsupported shape: {shape_name}")

    return image, box


def save_sample(split: str, shape_name: ShapeName, index: int, rng: random.Random) -> None:
    """Create one image and its matching YOLO annotation file."""
    class_id = next(class_id for class_id, name in CLASS_NAMES.items() if name == shape_name)
    image, box = create_shape(rng, shape_name)
    stem = f"{shape_name}_{index:03d}"

    image_path = DATASET_ROOT / "images" / split / f"{stem}.png"
    label_path = DATASET_ROOT / "labels" / split / f"{stem}.txt"
    image.save(image_path)

    x_center, y_center, width, height = box.to_yolo(IMAGE_SIZE, IMAGE_SIZE)
    label_path.write_text(
        f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n",
        encoding="utf-8",
    )


def generate_split(split: str, samples_per_class: int, rng: random.Random) -> None:
    """Generate the requested number of circles and squares for one split."""
    for shape_name in CLASS_NAMES.values():
        for index in range(1, samples_per_class + 1):
            save_sample(split, shape_name, index, rng)


def write_data_yaml(dataset_path: Path | None = None) -> None:
    """Write data.yaml and explicitly update its names item."""
    resolved_dataset_path = (dataset_path or DATASET_ROOT).resolve().as_posix()
    DATA_YAML.write_text(
        "\n".join(
            [
                f"path: {resolved_dataset_path}",
                "train: images/train",
                "val: images/val",
                "",
                "names:",
                "  0: circle",
                "  1: square",
                "",
            ]
        ),
        encoding="utf-8",
    )


def count_generated_files() -> dict[str, int]:
    """Return image/label counts for a simple integrity check."""
    counts: dict[str, int] = {}
    for split in ("train", "val"):
        counts[f"{split}_images"] = len(list((DATASET_ROOT / "images" / split).glob("*.png")))
        counts[f"{split}_labels"] = len(list((DATASET_ROOT / "labels" / split).glob("*.txt")))
    return counts


def main() -> None:
    rng = random.Random(42)
    prepare_directories(clean=True)
    generate_split("train", samples_per_class=30, rng=rng)
    generate_split("val", samples_per_class=3, rng=rng)
    write_data_yaml()

    counts = count_generated_files()
    print("Dataset created successfully:")
    print(f"  train: {counts['train_images']} images, {counts['train_labels']} labels")
    print(f"  val:   {counts['val_images']} images, {counts['val_labels']} labels")
    print(f"  data.yaml: {DATA_YAML}")


if __name__ == "__main__":
    main()
