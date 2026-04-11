from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onnx import FastONNXDetector


INPUT_DIR = ROOT / "yolo" / "predict" / "images"
OUTPUT_DIR = ROOT / "test" / "detect"
MODEL_PATH = ROOT / "yolo" / "best.onnx"
SAVE_LETTERBOX_PREVIEW = False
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


def _save_letterbox_preview(detector: FastONNXDetector, image, output_path: Path) -> None:
    # Keep test visualization aligned with detector preprocess (YOLO-style letterbox).
    letterboxed, _, _, _ = detector._letterbox(image, (detector.input_h, detector.input_w))
    preview_path = output_path.with_name(f"{output_path.stem}_letterbox{output_path.suffix}")
    ok = cv2.imwrite(str(preview_path), letterboxed)
    if not ok:
        raise RuntimeError(f"Failed to write letterbox preview image: {preview_path}")


def _validate_model_input_aspect(detector: FastONNXDetector, image) -> None:
    image_h, image_w = image.shape[:2]
    model_h, model_w = detector.input_h, detector.input_w
    image_landscape = image_w >= image_h
    model_landscape = model_w >= model_h

    if image_landscape != model_landscape:
        raise RuntimeError(
            "ONNX input shape does not match image orientation: "
            f"model={model_h}x{model_w}, image={image_h}x{image_w}. "
            "This is usually caused by exporting with swapped imgsz order. "
            "Re-export with imgsz=(height, width), e.g. (270, 480)."
        )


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

        if total == 0:
            _validate_model_input_aspect(detector, image)

        detections = detector.detect(image)
        annotated = _draw_detections(image, detections)

        output_path = OUTPUT_DIR / image_path.name
        ok = cv2.imwrite(str(output_path), annotated)
        if not ok:
            raise RuntimeError(f"Failed to write image: {output_path}")
        if SAVE_LETTERBOX_PREVIEW:
            _save_letterbox_preview(detector, image, output_path)

        total += 1
        print(f"saved {output_path.name} detections={len(detections)}")

    print(f"done: {total} images -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
