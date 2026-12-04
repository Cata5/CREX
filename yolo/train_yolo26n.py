from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo26n.pt")
    model.train(
        data="yolo/yolo_formatted/data.yaml",
        epochs=30,
        imgsz=320,
        batch=32,
        device=0,
        workers=4,
        patience=8,
        amp=True,
        optimizer="AdamW",
        lr0=1e-3,
        project="yolo/runs",
        name="yolo26n",
        exist_ok=True,
        plots=True,
    )
