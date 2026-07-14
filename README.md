# Fruit Instance Segmentation Project

Bu loyiha daraxtdagi mevalarni ajratish (Instance Segmentation) va ularni sanash uchun mo'ljallangan. 
YOLOv8 Segmentation modelidan foydalanilgan.

## Papka Strukturasi

```text
fruit_segmentation/
│
├── data/                  # Dataset qismi (images, labels)
│   ├── train/
│   │   ├── images/      # O'qitish rasmlari (.jpg, .png)
│   │   └── labels/      # YOLO segmentatsiya maskalari (.txt)
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│
├── data.yaml              # Dataset konfiguratsiyasi
├── requirements.txt       # Kutubxonalar ro'yxati
├── train.py               # Modelni o'qitish (Augmentation, GPU, Early Stopping)
└── predict.py             # Inference (bashorat), vizualizatsiya va sanash
```

## O'rnatish

```bash
pip install -r requirements.txt
```

## Qanday ishlatiladi?

1. **Dataset tayyorlash:**
   `data/` papkasi ichiga rasmlaringiz va YOLO formatidagi segmentatsiya (.txt) labellarini joylashtiring.

2. **Modelni o'qitish:**
   ```bash
   python train.py
   ```
   *Model o'qitish davomida eng yaxshi versiyani `runs/segment/fruit_model/weights/best.pt` da saqlaydi.*

3. **Inference (Test qilish va sanash):**
   ```bash
   python predict.py --image data/val/images/test1.jpg --conf 0.3
   ```
   *Agar test paytida false positive (xato topilgan ob'ektlar) ko'p bo'lsa, `--conf` qiymatini oshiring (masalan: `0.5`).*
