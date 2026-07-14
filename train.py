import os
import torch
from ultralytics import YOLO

def train_model():
    """
    YOLOv8 Object Detection modelini o'qitish funksiyasi.
    """
    # 1. GPU mavjudligini tekshirish (Optimizatsiya)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[*] O'qitish uchun tanlangan qurilma: {device}")

    # 2. YOLOv8 Object Detection modelini yuklash
    model = YOLO('yolov8m.pt') 

    # 3. Modelni o'qitish (Training)
    print("[*] Model o'qitish boshlandi...")
    
    results = model.train(
        data='c:/Users/user/Desktop/fruit_segmentation/tut-sanash-1/data.yaml', # Dataset konfiguratsiyasi
        epochs=30,               # Kichik dataset uchun 30 ta yetarli
        patience=10,             # Early stopping
        imgsz=640,               # Rasm o'lchami
        batch=4,                 # Batch size (kattaroq bo'lsa xato berishi mumkin)
        device=device,           # GPU yoki CPU
        project='c:/Users/user/Desktop/fruit_segmentation/runs/detect',   # Natijalar saqlanadigan papka (detect)
        name='fruit_model',      # Model nomi
        save=True,               # Eng yaxshi modelni saqlash (best.pt)
        
        # --- Data Augmentation parametrlari ---
        degrees=15.0,            # Rotation (aylantirish)
        scale=0.5,               # Scaling (kattalashtirish/kichiklashtirish)
        fliplr=0.5,              # Gorizontal aylantirish (flipping)
        flipud=0.2,              # Vertikal aylantirish
        hsv_h=0.015,             # Hue (rang o'zgarishi)
        hsv_s=0.7,               # Saturation
        hsv_v=0.4,               # Brightness (yorug'lik)
        
        workers=2                # Dataloader tezligi
    )
    
    print("[*] O'qitish yakunlandi!")
    print(f"[*] Eng yaxshi model 'runs/detect/fruit_model/weights/best.pt' manzilida saqlandi.")

if __name__ == '__main__':
    train_model()
