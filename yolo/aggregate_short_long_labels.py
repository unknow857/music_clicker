from __future__ import annotations

from pathlib import Path
import re

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "train_dataset" / "images"
LABEL_DIR = ROOT / "train_dataset" / "labels"
CLASSES_TXT = ROOT / "classes.txt"
DATASET_YAML = ROOT / "dataset.yaml"
CROP_X_MIN = 700
CROP_X_MAX = 1250
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_class_names() -> list[str]:
    if CLASSES_TXT.exists():
        names = [line.strip() for line in CLASSES_TXT.read_text(encoding="utf-8").splitlines() if line.strip()]
        if names:
            return names

    if DATASET_YAML.exists():
        data = yaml.safe_load(DATASET_YAML.read_text(encoding="utf-8")) or {}
        names = data.get("names", {})
        if isinstance(names, dict):
            # Keep index order for numeric keys in yaml dict.
            result = []
            for k in sorted(names.keys(), key=lambda x: int(x)):
                result.append(str(names[k]))
            if result:
                return result
        if isinstance(names, list) and names:
            return [str(x) for x in names]

    raise RuntimeError("No class names found in classes.txt or dataset.yaml")


def build_merge_map(class_names: list[str]) -> dict[int, int]:
    short_ids = set()
    long_ids = set()
    for idx, name in enumerate(class_names):
        label = name.strip()
        if label.endswith("短"):
            short_ids.add(idx)
        elif label.endswith("长"):
            long_ids.add(idx)

    if not short_ids or not long_ids:
        raise RuntimeError(
            f"Cannot infer both groups from class names: {class_names}. "
            "Need labels ending with '短' and '长'."
        )

    overlap = short_ids & long_ids
    if overlap:
        raise RuntimeError(f"Class ids overlap in short/long groups: {sorted(overlap)}")

    return {i: (0 if i in short_ids else 1 if i in long_ids else -1) for i in range(len(class_names))}


def remap_label_files(remap: dict[int, int]) -> tuple[int, int]:
    changed_files = 0
    changed_lines = 0

    if not LABEL_DIR.exists():
        raise RuntimeError(f"Label directory not found: {LABEL_DIR}")

    for label_file in sorted(LABEL_DIR.glob("*.txt")):
        original_lines = label_file.read_text(encoding="utf-8").splitlines()
        new_lines = []
        file_changed = False

        for line in original_lines:
            s = line.strip()
            if not s:
                new_lines.append(line)
                continue

            parts = s.split()
            if not parts:
                new_lines.append(line)
                continue

            if not re.fullmatch(r"\d+", parts[0]):
                new_lines.append(line)
                continue

            old_id = int(parts[0])
            if old_id not in remap or remap[old_id] == -1:
                raise RuntimeError(f"Unknown class id {old_id} in {label_file}")

            new_id = remap[old_id]
            if new_id != old_id:
                parts[0] = str(new_id)
                file_changed = True
                changed_lines += 1

            new_lines.append(" ".join(parts))

        if file_changed:
            label_file.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            changed_files += 1

    return changed_files, changed_lines


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, value))


def _remap_bbox_after_crop(
    class_id: int,
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    image_w: int,
    crop_x_min: int,
    crop_x_max: int,
) -> str | None:
    x1 = (x_center - width * 0.5) * image_w
    x2 = (x_center + width * 0.5) * image_w

    clipped_x1 = max(x1, float(crop_x_min))
    clipped_x2 = min(x2, float(crop_x_max))
    if clipped_x2 <= clipped_x1:
        return None

    crop_w = float(crop_x_max - crop_x_min)
    new_x_center = ((clipped_x1 + clipped_x2) * 0.5 - crop_x_min) / crop_w
    new_width = (clipped_x2 - clipped_x1) / crop_w

    return (
        f"{class_id} "
        f"{_clip01(new_x_center):.12f} "
        f"{_clip01(y_center):.12f} "
        f"{_clip01(new_width):.12f} "
        f"{_clip01(height):.12f}"
    )


def crop_training_images_and_labels(crop_x_min: int, crop_x_max: int) -> tuple[int, int, int, int, int]:
    if not IMAGE_DIR.exists():
        raise RuntimeError(f"Image directory not found: {IMAGE_DIR}")
    if not LABEL_DIR.exists():
        raise RuntimeError(f"Label directory not found: {LABEL_DIR}")
    if crop_x_min < 0 or crop_x_min >= crop_x_max:
        raise ValueError(f"Invalid crop range: [{crop_x_min}, {crop_x_max})")

    crop_w = crop_x_max - crop_x_min
    image_files = sorted([p for p in IMAGE_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if not image_files:
        raise RuntimeError(f"No images found in: {IMAGE_DIR}")

    image_meta: list[tuple[Path, int, int, str | None, bool]] = []
    already_cropped_images = 0
    for image_file in image_files:
        with Image.open(image_file) as img:
            image_w, image_h = img.size
            is_already_cropped = image_w == crop_w
            if is_already_cropped:
                already_cropped_images += 1
            elif crop_x_max > image_w:
                raise RuntimeError(
                    f"Unsupported image width {image_w} in {image_file}. "
                    f"Expected >= {crop_x_max} (original) or == {crop_w} (already cropped)."
                )
            image_meta.append((image_file, image_w, image_h, img.format, is_already_cropped))

    changed_label_files = 0
    kept_boxes = 0
    dropped_boxes = 0

    for image_file, image_w, image_h, image_format, is_already_cropped in image_meta:
        label_file = LABEL_DIR / f"{image_file.stem}.txt"
        new_lines: list[str] = []
        old_clean_lines: list[str] = []

        if label_file.exists():
            old_clean_lines = [line.strip() for line in label_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            if is_already_cropped:
                new_lines = list(old_clean_lines)
                kept_boxes += len(new_lines)
            else:
                for line in old_clean_lines:
                    parts = line.split()
                    if len(parts) != 5:
                        raise RuntimeError(f"Invalid YOLO label line in {label_file}: {line}")
                    if not re.fullmatch(r"\d+", parts[0]):
                        raise RuntimeError(f"Invalid class id in {label_file}: {parts[0]}")

                    class_id = int(parts[0])
                    x_center, y_center, width, height = map(float, parts[1:5])
                    remapped_line = _remap_bbox_after_crop(
                        class_id=class_id,
                        x_center=x_center,
                        y_center=y_center,
                        width=width,
                        height=height,
                        image_w=image_w,
                        crop_x_min=crop_x_min,
                        crop_x_max=crop_x_max,
                    )
                    if remapped_line is None:
                        dropped_boxes += 1
                        continue

                    new_lines.append(remapped_line)
                    kept_boxes += 1

        if not is_already_cropped:
            with Image.open(image_file) as img:
                cropped = img.crop((crop_x_min, 0, crop_x_max, image_h))
                save_kwargs = {}
                if image_format:
                    save_kwargs["format"] = image_format
                cropped.save(image_file, **save_kwargs)

        if label_file.exists() and new_lines != old_clean_lines:
            content = "\n".join(new_lines)
            if content:
                content += "\n"
            label_file.write_text(content, encoding="utf-8")
            changed_label_files += 1

    return len(image_meta), already_cropped_images, changed_label_files, kept_boxes, dropped_boxes



def update_dataset_yaml() -> None:
    if not DATASET_YAML.exists():
        return

    data = yaml.safe_load(DATASET_YAML.read_text(encoding="utf-8")) or {}
    data["names"] = {0: "短", 1: "长"}
    data["nc"] = 2
    DATASET_YAML.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def update_classes_txt() -> None:
    CLASSES_TXT.write_text("短\n长\n", encoding="utf-8")


def remove_cache_files() -> int:
    removed = 0
    for cache_file in ROOT.rglob("*.cache"):
        cache_file.unlink(missing_ok=True)
        removed += 1
    return removed


def main() -> None:
    class_names = load_class_names()
    remap = build_merge_map(class_names)
    changed_files, changed_lines = remap_label_files(remap)
    total_images, already_cropped_images, cropped_label_files, kept_boxes, dropped_boxes = crop_training_images_and_labels(
        crop_x_min=CROP_X_MIN,
        crop_x_max=CROP_X_MAX,
    )
    update_dataset_yaml()
    update_classes_txt()
    removed_caches = remove_cache_files()

    print("Aggregation finished")
    print(f"Class names source count: {len(class_names)}")
    print(f"Changed label files: {changed_files}")
    print(f"Changed label lines: {changed_lines}")
    newly_cropped_images = total_images - already_cropped_images
    print(f"Total images scanned: {total_images}")
    print(f"Cropped images this run: {newly_cropped_images} (x=[{CROP_X_MIN}, {CROP_X_MAX}))")
    print(f"Already cropped images skipped: {already_cropped_images}")
    print(f"Changed cropped label files: {cropped_label_files}")
    print(f"Kept boxes after crop: {kept_boxes}")
    print(f"Dropped boxes after crop: {dropped_boxes}")
    print(f"Removed cache files: {removed_caches}")
    print("New classes: 0=短, 1=长")


if __name__ == "__main__":
    main()
