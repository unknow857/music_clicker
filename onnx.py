import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort


def _build_session(model_path: str, intra_op_threads: int, device: str) -> ort.InferenceSession:
    # ͳһ���� ONNX Runtime �Ự��֧�� cuda/cpu/auto �����豸���ԡ�
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 1
    so.intra_op_num_threads = max(1, intra_op_threads)
    so.log_severity_level = 3
    return ort.InferenceSession(
        model_path,
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )

def _pick_default_image() -> Optional[str]:
    # δ��ʽ����ͼƬʱ������ѡ·��˳���Զ���ѡһ�����ڿ��ٲ��ԡ�
    fixed_candidates = [
        "yolo/predict/images/frame_000064.jpg",
        "yolo/runs/val/predict/bus.jpg",
        "yolo/runs/val/predict/zidane.jpg",
    ]
    for p in fixed_candidates:
        if Path(p).is_file():
            return p

    glob_candidates = [
        "yolo/predict/images/*.jpg",
        "yolo/runs/val/predict/*.jpg",
        "yolo/train_dataset/images/*.jpg",
    ]
    for pattern in glob_candidates:
        matches = sorted(Path(".").glob(pattern))
        if matches:
            return str(matches[0])

    return None


class FastONNXDetector:
    """Low-latency detector for Ultralytics-exported ONNX models."""

    def __init__(
        self,
        model_path: str,
        conf_thres: float = 0.05,
        iou_thres: float = 0.45,
        intra_op_threads: int = max(1, (os.cpu_count() or 1) // 2),
        warmup_runs: int = 3,
        pre_nms_topk: int = 300,
        max_det: int = 100,
        nms_mode: str = "auto",
        device: str = "cuda",
    ) -> None:
        # nms_mode:
        # auto: ԭʼ������ NMS���˵��� 6 �������������ض�
        # on:   ǿ���� NMS
        # off:  ���� NMS����������ȡ TopK
        if nms_mode not in {"auto", "on", "off"}:
            raise ValueError("nms_mode must be one of: auto, on, off")

        cv2.setNumThreads(1)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.pre_nms_topk = pre_nms_topk
        self.max_det = max_det
        self.nms_mode = nms_mode

        self.device = device.lower().strip()
        self.session = _build_session(model_path, intra_op_threads, self.device)
        self.providers = self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        input_shape = self.session.get_inputs()[0].shape
        self.input_h = int(input_shape[2])
        self.input_w = int(input_shape[3])
        self.input_tensor = np.empty((1, 3, self.input_h, self.input_w), dtype=np.float32)

        self._warmup(warmup_runs)

    def _warmup(self, warmup_runs: int) -> None:
        # Ԥ�ȿɼ�����֡��������������ʵʱ�������ȶ���
        if warmup_runs <= 0:
            return
        dummy = np.zeros((1, 3, self.input_h, self.input_w), dtype=np.float32)
        for _ in range(warmup_runs):
            self.session.run([self.output_name], {self.input_name: dummy})

    @staticmethod
    def _letterbox(image: np.ndarray, new_shape: Tuple[int, int], color: Tuple[int, int, int] = (114, 114, 114)) -> Tuple[np.ndarray, float, int, int]:
        # �� Ultralytics һ�µĵȱ������� + ���ߣ�����Ŀ����״������
        h0, w0 = image.shape[:2]
        new_h, new_w = int(new_shape[0]), int(new_shape[1])

        r = min(new_h / h0, new_w / w0)
        new_unpad_w = int(round(w0 * r))
        new_unpad_h = int(round(h0 * r))

        dw = new_w - new_unpad_w
        dh = new_h - new_unpad_h
        dw /= 2.0
        dh /= 2.0

        if (w0, h0) != (new_unpad_w, new_unpad_h):
            image = cv2.resize(image, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)

        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))

        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return image, r, left, top

    def _preprocess(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, float, int, int, int, int]:
        # Ԥ��������:
        # input_tensor: NCHW float32
        # gain/pad_x/pad_y: ���任��ԭͼ������������
        # w0/h0: ԭͼ�ߴ�
        h0, w0 = image_bgr.shape[:2]
        letterboxed, gain, pad_x, pad_y = self._letterbox(image_bgr, (self.input_h, self.input_w))

        rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
        chw = rgb.transpose(2, 0, 1)
        np.multiply(chw, 1.0 / 255.0, out=self.input_tensor[0], casting="unsafe")
        return self.input_tensor, gain, pad_x, pad_y, w0, h0

    @staticmethod
    def _clip_boxes(boxes_xyxy: np.ndarray, image_w: int, image_h: int) -> None:
        # �������ü���ͼ����Χ������Խ����Ӱ�������߼���
        boxes_xyxy[:, 0] = np.clip(boxes_xyxy[:, 0], 0, image_w)
        boxes_xyxy[:, 1] = np.clip(boxes_xyxy[:, 1], 0, image_h)
        boxes_xyxy[:, 2] = np.clip(boxes_xyxy[:, 2], 0, image_w)
        boxes_xyxy[:, 3] = np.clip(boxes_xyxy[:, 3], 0, image_h)

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float, max_det: int) -> np.ndarray:
        # �� numpy NMS���������Ӹߵ��ͱ��������Ƹ� IoU �ص�����
        if boxes.size == 0:
            return np.empty((0,), dtype=np.int64)

        order = scores.argsort()[::-1]
        keep: List[int] = []

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)

        while order.size > 0 and len(keep) < max_det:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break

            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            union = areas[i] + areas[rest] - inter
            iou = inter / np.maximum(union, 1e-6)

            order = rest[iou <= iou_thres]

        return np.asarray(keep, dtype=np.int64)

    @staticmethod
    def _top_indices(scores: np.ndarray, max_det: int) -> np.ndarray:
        # ���� NMS ʱ�ļ��� TopK ѡ����
        if scores.size == 0:
            return np.empty((0,), dtype=np.int64)
        order = scores.argsort()[::-1]
        return order[:max_det]

    @staticmethod
    def _is_end2end_six_columns(pred: np.ndarray) -> bool:
        # �����ж��Ƿ�Ϊ�˵���������ʽ [x1,y1,x2,y2,conf,cls]��
        if pred.ndim != 2 or pred.shape[1] != 6 or pred.shape[0] == 0:
            return False

        cls_col = pred[:, 5]
        conf_col = pred[:, 4]

        cls_integer_ratio = float(np.mean(np.abs(cls_col - np.round(cls_col)) < 1e-3))
        cls_non_negative = float(cls_col.min()) >= -1e-3
        conf_in_range = float(conf_col.min()) >= -1e-3 and float(conf_col.max()) <= 1.0 + 1e-3
        xyxy_like_x = float(np.mean(pred[:, 2] > pred[:, 0])) > 0.7
        xyxy_like_y = float(np.mean(pred[:, 3] > pred[:, 1])) > 0.7

        return bool(cls_integer_ratio > 0.95 and cls_non_negative and conf_in_range and xyxy_like_x and xyxy_like_y)

    def _decode(
        self,
        raw_output: np.ndarray,
        gain: float,
        pad_x: int,
        pad_y: int,
        image_w: int,
        image_h: int,
    ) -> List[Dict[str, float]]:
        # ͳһ������������:
        # 1) �˵��� 6 �и�ʽ
        # 2) ԭʼ YOLO ͷ������������ xywh + ���� + NMS��
        pred = raw_output
        if pred.ndim == 3:
            pred = pred[0]

        if pred.ndim == 2 and pred.shape[0] < pred.shape[1]:
            pred = pred.T

        if pred.ndim != 2 or pred.shape[1] < 6:
            return []

        if self._is_end2end_six_columns(pred):
            # End-to-end exported model output: [x1, y1, x2, y2, conf, cls]
            boxes_xyxy = pred[:, :4].copy()
            boxes_xyxy[:, [0, 2]] -= float(pad_x)
            boxes_xyxy[:, [1, 3]] -= float(pad_y)
            boxes_xyxy /= gain
            self._clip_boxes(boxes_xyxy, image_w, image_h)
            scores = pred[:, 4]
            class_ids = pred[:, 5].astype(np.int64)

            mask = scores >= self.conf_thres
            if not np.any(mask):
                return []

            boxes_xyxy = boxes_xyxy[mask]
            scores = scores[mask]
            class_ids = class_ids[mask]

            if self.nms_mode == "on":
                keep = self._nms(boxes_xyxy, scores, self.iou_thres, self.max_det)
            else:
                keep = self._top_indices(scores, self.max_det)

        else:
            # Raw model output: [x, y, w, h, obj/cls, cls...] then decode + optional NMS
            boxes_xywh = pred[:, :4]

            if pred.shape[1] == 6:
                cls_scores = pred[:, 4:]
                class_ids = cls_scores.argmax(axis=1)
                scores = cls_scores[np.arange(cls_scores.shape[0]), class_ids]
            else:
                obj = pred[:, 4]
                cls_scores = pred[:, 5:]
                class_ids = cls_scores.argmax(axis=1)
                scores = obj * cls_scores[np.arange(cls_scores.shape[0]), class_ids]

            mask = scores >= self.conf_thres
            if not np.any(mask):
                return []

            boxes_xywh = boxes_xywh[mask]
            scores = scores[mask]
            class_ids = class_ids[mask]

            if scores.shape[0] > self.pre_nms_topk:
                topk_idx = np.argpartition(scores, -self.pre_nms_topk)[-self.pre_nms_topk:]
                boxes_xywh = boxes_xywh[topk_idx]
                scores = scores[topk_idx]
                class_ids = class_ids[topk_idx]

            x = boxes_xywh[:, 0]
            y = boxes_xywh[:, 1]
            w = boxes_xywh[:, 2]
            h = boxes_xywh[:, 3]

            x1 = (x - 0.5 * w - float(pad_x)) / gain
            y1 = (y - 0.5 * h - float(pad_y)) / gain
            x2 = (x + 0.5 * w - float(pad_x)) / gain
            y2 = (y + 0.5 * h - float(pad_y)) / gain
            boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
            self._clip_boxes(boxes_xyxy, image_w, image_h)

            if self.nms_mode == "off":
                keep = self._top_indices(scores, self.max_det)
            else:
                keep = self._nms(boxes_xyxy, scores, self.iou_thres, self.max_det)

        results: List[Dict[str, float]] = []
        # ����ͬʱ���� bbox �� center�����ڲ�ͬҵ�����á�
        for i in keep:
            bx1, by1, bx2, by2 = boxes_xyxy[i]
            cx = (bx1 + bx2) * 0.5
            cy = (by1 + by2) * 0.5
            results.append(
                {
                    "class_id": int(class_ids[i]),
                    "confidence": float(scores[i]),
                    "x1": float(bx1),
                    "y1": float(by1),
                    "x2": float(bx2),
                    "y2": float(by2),
                    "center_x": float(cx),
                    "center_y": float(cy),
                }
            )
        return results

    def detect(self, image_bgr: np.ndarray) -> List[Dict[str, float]]:
        # �����������ڣ�Ԥ���� -> session.run -> ���롣
        inp, gain, pad_x, pad_y, image_w, image_h = self._preprocess(image_bgr)
        output = self.session.run([self.output_name], {self.input_name: inp})[0]
        return self._decode(output, gain, pad_x, pad_y, image_w, image_h)

    def detect_centers(self, image_bgr: np.ndarray) -> List[Tuple[float, float]]:
        # �����ӿڣ����������ĵ����ꡣ
        detections = self.detect(image_bgr)
        return [(d["center_x"], d["center_y"]) for d in detections]


def main() -> None:
    # �����п��ٲ������ڡ�
    parser = argparse.ArgumentParser(description="ONNX low-latency inference for center points.")
    parser.add_argument("--model", default="yolo/best.onnx", help="ONNX model path")
    parser.add_argument("--image", default=None, help="Input image path. If omitted, script auto-picks one image.")
    parser.add_argument("--conf", type=float, default=0.05, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--nms", choices=["auto", "on", "off"], default="auto", help="NMS mode")
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda", help="Inference device")
    parser.add_argument(
        "--threads",
        type=int,
        default=max(1, (os.cpu_count() or 1) // 2),
        help="CPU intra-op threads",
    )
    args = parser.parse_args()

    image_path = args.image if args.image else _pick_default_image()
    if not image_path:
        raise FileNotFoundError("No image found. Please pass --image /path/to/image.jpg")

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    detector = FastONNXDetector(
        model_path=args.model,
        conf_thres=args.conf,
        iou_thres=args.iou,
        intra_op_threads=args.threads,
        nms_mode=args.nms,
        device=args.device,
    )

    t0 = time.perf_counter()
    centers = detector.detect_centers(image)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    print(f"image={image_path}")
    print(f"device={detector.device} providers={detector.providers}")
    print(f"latency_ms={latency_ms:.2f}")
    print("centers_xy=", centers)


if __name__ == "__main__":
    main()
