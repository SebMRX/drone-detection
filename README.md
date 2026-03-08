# UAV/Drone Real-Time Detection & Tracking System

Gerçek zamanlı İnsansız Hava Aracı (İHA/UAV) tespiti ve takibi için geliştirilmiş bilgisayarla görü sistemi.
YOLOv8 derin öğrenme mimarisi ve Centroid Tracker algoritması kullanılarak Python ve OpenCV ile inşa edilmiştir.

---

## Demo

![Drone Detection Demo](src/output/drone1_result.jpg)

> `drone 0.48` — Model, yeşil sınırlayıcı kutu (bounding box) ile dronu tespit etti.
> `ID:0` — Centroid Tracker, nesneye benzersiz bir kimlik atadı.

---

## Sistem Mimarisi

```
Ham Video/Görüntü
       │
       ▼
┌─────────────────┐
│  YOLOv8 Model   │  ← Drone sınıflandırması + güven skoru (confidence)
│  (Inference)    │
└────────┬────────┘
         │  Bounding Box koordinatları (x1, y1, x2, y2)
         ▼
┌─────────────────┐
│ Centroid Tracker│  ← Kareler arası ID tutma (Euclidean mesafe)
│  (IoU + dist)   │
└────────┬────────┘
         │
         ▼
  Annotated Çıktı (Video / Görüntü)
```

---

## Teknik Altyapı

### Nesne Tespiti — YOLOv8
- **Model:** YOLOv8n (nano) — düşük gecikme, gerçek zamanlı çalışma
- **Veri Seti:** 6.988 drone görseli (Roboflow Universe — CC BY 4.0)
- **Eğitim:** 10 epoch, 416×416 çözünürlük
- **Metrik:** IoU (Intersection over Union)

$$IoU = \frac{|B_{pred} \cap B_{gt}|}{|B_{pred} \cup B_{gt}|}$$

### Nesne Takibi — Centroid Tracker
- Her tespit edilen nesnenin merkez noktası (centroid) hesaplanır
- Kareler arası nesne eşleştirmesi **Euclidean mesafe** ile yapılır
- `max_disappeared=30` parametresi ile geçici kaybolmaları tolere eder
- Savunma uygulamalarındaki **hedef takip (target tracking)** sistemleriyle aynı prensip

---

## Kurulum

```bash
# Depoyu klonla
git clone https://github.com/KULLANICI_ADIN/drone-detection.git
cd drone-detection

# Sanal ortam oluştur
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# Bağımlılıkları yükle
pip install -r requirements.txt
```

---

## Model Eğitimi

```bash
cd src
python -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.train(data='../data/drone_dataset/data.yaml', epochs=10, imgsz=416, batch=8, name='drone_model', project='../runs')
"
```

---

## Kullanım

```bash
cd src

# Resim üzerinde test
python detect.py --source ../data/drone1.jpg

# Video üzerinde test
python detect.py --source ../data/video.mp4

# Güven eşiğini ayarla
python detect.py --source ../data/drone1.jpg --conf 0.3

# Çıktı kaydetme
python detect.py --source ../data/video.mp4 --no-save
```

---

## Proje Yapısı

```
drone-detection/
├── src/
│   ├── detect.py        # Ana tespit ve takip pipeline'ı
│   ├── tracker.py       # Centroid Tracker implementasyonu
│   └── output/          # İşlenmiş çıktılar
├── data/
│   └── drone_dataset/   # YOLOv8 formatında eğitim verisi
├── requirements.txt
└── README.md
```

---

## Teknoloji Yığını

| Katman | Teknoloji |
|---|---|
| Dil | Python 3.13 |
| Derin Öğrenme | PyTorch + Ultralytics YOLOv8 |
| Görüntü İşleme | OpenCV 4.13 |
| Takip Algoritması | Centroid Tracker (Euclidean dist.) |
| Veri Seti | Roboflow Universe (CC BY 4.0) |

---

## Savunma Sanayii Bağlamı

Bu sistem; İstihbarat, Gözetleme ve Keşif (ISR) uygulamalarında kullanılan gerçek zamanlı UAV tespit mimarilerinin yazılımsal bir prototipidir. Geliştirilen pipeline;

- **Counter-UAS (C-UAS)** sistemlerinde optik tehdit tespiti
- **Sınır güvenliği** gözetleme sistemleri
- **Kritik altyapı koruma** uygulamaları

senaryolarına doğrudan uygulanabilir niteliktedir.

---

## Geliştirici

**Ege Velimahmutoğlu**
Yazılım Mühendisliği
