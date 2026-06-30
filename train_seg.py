from ultralytics import YOLO

model = YOLO("yolov8n-seg.pt")

model.train(

    data=r"E:\PROYEKCV\Pothole_Segmentation_YOLOv8\data.yaml",

    epochs=20,

    imgsz=640,

    batch=4,

    workers=0,

    device="cpu"

)