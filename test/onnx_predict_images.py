from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onnx import FastONNXDetector


INPUT_DIR = Path(r"D:\pythonproject\data\predect")
OUTPUT_DIR = Path(r"D:\pythonproject\data\runs\predict")
MODEL_PATH = ROOT / "yolo" / "best.onnx"
SAVE_CROP_PREVIEW = False
CONF_THRES = 0.25
IOU_THRES = 0.45


def _draw_detections(image, detections):
    annotated = image.copy()
    for det in detections:
        x1 = int(round(det["x1"]))
        y1 = int(round(det["y1"]))
        x2 = int(round(det["x2"]))
        y2 = int(round(det["y2"]))
        class_id = int(det["class_id"])
        confidence = float(det["confidence"])

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{class_id}:{confidence:.2f}"
        label_y = max(20, y1 - 8)
        cv2.putText(
            annotated,
            label,
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return annotated


def _crop_to_aspect_ratio(image, target_width: int, target_height: int):
    image_h, image_w = image.shape[:2]
    target_ratio = target_width / target_height
    image_ratio = image_w / image_h

    if abs(image_ratio - target_ratio) < 1e-6:
        return image

    if image_ratio > target_ratio:
        crop_w = int(round(image_h * target_ratio))
        crop_w = max(1, min(crop_w, image_w))
        left = (image_w - crop_w) // 2
        right = left + crop_w
        return image[:, left:right]

    crop_h = int(round(image_w / target_ratio))
    crop_h = max(1, min(crop_h, image_h))
    top = (image_h - crop_h) // 2
    bottom = top + crop_h
    return image[top:bottom, :]


def _save_crop_preview(detector: FastONNXDetector, image, output_path: Path) -> None:
    cropped = _crop_to_aspect_ratio(image, detector.input_w, detector.input_h)
    preview_path = output_path.with_name(f"{output_path.stem}_crop{output_path.suffix}")
    ok = cv2.imwrite(str(preview_path), cropped)
    if not ok:
        raise RuntimeError(f"Failed to write crop preview image: {preview_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        [*INPUT_DIR.glob("*.jpg"), *INPUT_DIR.glob("*.jpeg"), *INPUT_DIR.glob("*.png"), *INPUT_DIR.glob("*.bmp")]
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in: {INPUT_DIR}")

    detector = FastONNXDetector(
        model_path=str(MODEL_PATH),
        conf_thres=CONF_THRES,
        iou_thres=IOU_THRES,
        nms_mode="auto",
    )

    total = 0
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"skip unreadable image: {image_path}")
            continue

        cropped = _crop_to_aspect_ratio(image, detector.input_w, detector.input_h)
        if total == 0:
            cropped_h, cropped_w = cropped.shape[:2]
            expected_ratio = detector.input_w / detector.input_h
            actual_ratio = cropped_w / cropped_h
            if abs(actual_ratio - expected_ratio) > 1e-3:
                raise RuntimeError(
                    "Cropped image still does not match ONNX input aspect ratio: "
                    f"expected={detector.input_h}x{detector.input_w}, cropped={cropped_h}x{cropped_w}"
                )

        detections = detector.detect(cropped)
        annotated = _draw_detections(cropped, detections)

        output_path = OUTPUT_DIR / image_path.name
        ok = cv2.imwrite(str(output_path), annotated)
        if not ok:
            raise RuntimeError(f"Failed to write image: {output_path}")
        if SAVE_CROP_PREVIEW:
            _save_crop_preview(detector, image, output_path)

        total += 1
        print(f"saved {output_path.name} detections={len(detections)}")

    print(f"done: {total} images -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
