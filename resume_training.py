from ultralytics import YOLO

model = YOLO(
    r"E:\PROYEKCV\runs\segment\train-2\weights\best.pt"
)

model.train(
    data=r"E:\PROYEKCV\Pothole_Segmentation_YOLOv8\data.yaml",
    epochs=30,          # tambah 30 epoch
    imgsz=640,
    batch=4,
    workers=0,
    device="cpu",
    project=r"E:\PROYEKCV\runs\segment",
    name="train-3"
)