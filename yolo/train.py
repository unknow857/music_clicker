from ultralytics import YOLO
import os

#图片原始大小
img_width = 1920
img_height = 1080
#训练时的输入大小
train_width=480
train_height=270


os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE" # 解决 OpenMP 冲突错误

def train():
    model = YOLO("yolo26n.yaml").load("yolo26n.pt")  # build from YAML and transfer weights

    # Train the model
    results = model.train(data="dataset.yaml", epochs=100, imgsz=(train_width, train_height),
                          batch=0.8,dropout=0.5,
                            translate=0.0,   # 关闭平移
                            flipud=0.0,      # 关闭上下翻转
                            degrees=0.0,     # 关闭旋转
                            scale=0.0  ,      # 关闭缩放
                          fliplr=0.0,mosaic=0.0,erasing=0.0)

    #results = model.train(data="dataset.yaml", epochs=100, imgsz=640,classes=[0,1,4,5,6,7],batch=0.8,cache=False,dropout=0.5)

def predict():
    model = YOLO(r"C:\Users\admin\Desktop\a123\mu\best.pt")  # load a custom model
    # Validate the model
    results = model.predict(source=r"C:\Users\admin\Desktop\a123\mu\predict\images", conf=0.25, save=True)  # predict on an image)




if __name__ == "__main__":
    predict()
