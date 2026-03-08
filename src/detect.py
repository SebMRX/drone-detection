"""
UAV/Drone Gercek Zamanli Tespit ve Takip Sistemi
Yazar: Ege Velimahmutoglu
Kullanim: python detect.py --source data/video.mp4
          python detect.py --source 0          (webcam)
          python detect.py --source data/img.jpg
"""

import argparse
import cv2
import time
from pathlib import Path
from ultralytics import YOLO

from tracker import CentroidTracker


# ─── Sabitler ──────────────────────────────────────────────────────────────────
MODEL_PATH   = "../runs/detect/runs/drone_model/weights/best.pt"
CONF_THRESH  = 0.40            # Minimum guven esigi
IOU_THRESH   = 0.45            # Non-max suppression IoU esigi
DRONE_CLASS  = 0               # COCO: 0=person; UAV modeli kullanirsan degistir
TARGET_CLASS = None            # None = tum siniflar; int = sadece o sinif

BOX_COLOR      = (0, 255, 80)   # BGR - tespit kutusu rengi
ID_COLOR       = (255, 255, 0)  # BGR - ID etiketi rengi
CENTROID_COLOR = (0, 0, 255)    # BGR - merkez nokta rengi
FONT           = cv2.FONT_HERSHEY_SIMPLEX
# ───────────────────────────────────────────────────────────────────────────────


def load_model(model_path: str) -> YOLO:
    print(f"[INFO] Model yukleniyor: {model_path}")
    model = YOLO(model_path)
    print(f"[INFO] Model hazir | Siniflar: {len(model.names)}")
    return model


def open_source(source: str):
    """Video/webcam/resim kaynagini ac, tip dondur."""
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
        src_type = "webcam"
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Kaynak bulunamadi: {source}")
        ext = path.suffix.lower()
        if ext in [".jpg", ".jpeg", ".png", ".bmp"]:
            src_type = "image"
            cap = None
        else:
            cap = cv2.VideoCapture(str(path))
            src_type = "video"
    return cap, src_type


def draw_detections(frame, boxes, tracker_objects):
    """Tum tespit kutularini ve takip ID'lerini kareye ciz."""
    # Bounding box'lar
    for (x1, y1, x2, y2, conf, cls_name) in boxes:
        label = f"{cls_name} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
        cv2.putText(frame, label, (x1, y1 - 8),
                    FONT, 0.55, BOX_COLOR, 2)

    # Centroid + ID
    for obj_id, centroid in tracker_objects.items():
        cx, cy = centroid
        cv2.circle(frame, (cx, cy), 5, CENTROID_COLOR, -1)
        cv2.putText(frame, f"ID:{obj_id}", (cx + 7, cy - 7),
                    FONT, 0.55, ID_COLOR, 2)

    return frame


def run_on_image(model, source, conf, iou):
    """Tek resim uzerinde tespit."""
    frame = cv2.imread(source)
    if frame is None:
        print(f"[HATA] Resim yuklenemedi: {source}")
        return

    results = model(frame, conf=conf, iou=iou, verbose=False)[0]
    boxes = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf_val = float(box.conf[0])
        cls_id   = int(box.cls[0])
        cls_name = model.names[cls_id]
        if TARGET_CLASS is not None and cls_id != TARGET_CLASS:
            continue
        boxes.append((x1, y1, x2, y2, conf_val, cls_name))

    ct = CentroidTracker()
    bb_only = [(b[0], b[1], b[2], b[3]) for b in boxes]
    objects = ct.update(bb_only)

    frame = draw_detections(frame, boxes, objects)
    cv2.putText(frame, f"Tespit: {len(boxes)}", (10, 30),
                FONT, 0.9, (255, 255, 255), 2)

    out_path = Path("output") / (Path(source).stem + "_result.jpg")
    out_path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out_path), frame)
    print(f"[OK] Sonuc kaydedildi: {out_path}")

    cv2.imshow("Drone Detection", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_on_video(model, source, conf, iou, save_output=True):
    """Video / webcam uzerinde gercek zamanli tespit ve takip."""
    cap, src_type = open_source(source)
    if cap is None or not cap.isOpened():
        print(f"[HATA] Video acilamadi: {source}")
        return

    # Cikti video yazici
    writer = None
    if save_output:
        fps_src  = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = Path("output") / (Path(source).stem + "_result.mp4") \
                   if src_type == "video" else Path("output/webcam_result.mp4")
        out_path.parent.mkdir(exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_src, (w, h))
        print(f"[INFO] Cikti: {out_path}")

    ct = CentroidTracker(max_disappeared=30)
    frame_count = 0
    fps_display = 0.0
    t_prev = time.time()

    print("[INFO] Calistiriliyor... Cikmak icin 'q' tusuna bas.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── Model Inference ──
        results = model(frame, conf=conf, iou=iou, verbose=False)[0]

        boxes = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf_val = float(box.conf[0])
            cls_id   = int(box.cls[0])
            cls_name = model.names[cls_id]
            if TARGET_CLASS is not None and cls_id != TARGET_CLASS:
                continue
            boxes.append((x1, y1, x2, y2, conf_val, cls_name))

        # ── Takip ──
        bb_only  = [(b[0], b[1], b[2], b[3]) for b in boxes]
        objects  = ct.update(bb_only)

        # ── Cizim ──
        frame = draw_detections(frame, boxes, objects)

        # FPS hesapla
        frame_count += 1
        if frame_count % 10 == 0:
            t_now = time.time()
            fps_display = 10 / (t_now - t_prev + 1e-9)
            t_prev = t_now

        cv2.putText(frame,
                    f"FPS: {fps_display:.1f} | Tespit: {len(boxes)} | Takip: {len(objects)}",
                    (10, 30), FONT, 0.75, (255, 255, 255), 2)

        if writer:
            writer.write(frame)

        cv2.imshow("UAV Drone Detection & Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[BITTI] Toplam kare: {frame_count}")


def main():
    parser = argparse.ArgumentParser(
        description="UAV/Drone Gercek Zamanli Tespit ve Takip Sistemi"
    )
    parser.add_argument("--source", type=str, default="0",
                        help="Video dosyasi, resim veya webcam index (varsayilan: 0)")
    parser.add_argument("--model", type=str, default=MODEL_PATH,
                        help="YOLO model yolu (varsayilan: yolov8n.pt)")
    parser.add_argument("--conf", type=float, default=CONF_THRESH,
                        help="Guven esigi (varsayilan: 0.40)")
    parser.add_argument("--iou", type=float, default=IOU_THRESH,
                        help="IoU esigi (varsayilan: 0.45)")
    parser.add_argument("--no-save", action="store_true",
                        help="Cikti video kaydedilmesin")
    args = parser.parse_args()

    model = load_model(args.model)

    src = args.source
    if Path(src).suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
        run_on_image(model, src, args.conf, args.iou)
    else:
        run_on_video(model, src, args.conf, args.iou,
                     save_output=not args.no_save)


if __name__ == "__main__":
    main()
