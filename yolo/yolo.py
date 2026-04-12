import os

from ultralytics import YOLO

IMG_WIDTH = 1920
IMG_HEIGHT = 1080
TRAIN_WIDTH = 480
TRAIN_HEIGHT = 270

# Ultralytics expects imgsz as (height, width), not (width, height).
TRAIN_IMGSZ = (TRAIN_HEIGHT, TRAIN_WIDTH)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def train():#训练模型
    model = YOLO("yolo26n.yaml").load("yolo26n.pt")
    model.train(
        data="dataset.yaml",
        epochs=150,
        imgsz=TRAIN_IMGSZ,
        batch=0.8,
        dropout=0.5,
        translate=0.0,#平移
        flipud=0.0, #上下翻转
        degrees=0.0,#旋转
        scale=0.0,#缩放
        fliplr=0.5,#左右翻转
        shear=0.0,#错切
        mosaic=0.0,#马赛克
        erasing=0.0,#随机擦除
    )


def predict():#使用训练好的模型进行预测
    model = YOLO(r"C:\Users\admin\Desktop\a123\mu\yolo\best.pt")
    model.predict(
        source=r"C:\Users\admin\Desktop\a123\mu\yolo\predict\images",
        imgsz=TRAIN_IMGSZ,
        conf=0.25,
        iou=0.45,
        save=True,
    )


def export():#导出模型为ONNX格式
    model = YOLO(r"C:\Users\admin\Desktop\a123\mu\yolo\best.pt")
    model.export(
        format="onnx",
        imgsz=TRAIN_IMGSZ,
        dynamic=False,
        simplify=True,
    )


if __name__ == "__main__":
    predict()
