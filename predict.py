import cv2
import numpy as np
from ultralytics import YOLO
import argparse
import os
import glob

def process_single_image(model, image_path, conf_thresh, output_dir):
    # Rasmni o'qish
    img = cv2.imread(image_path)
    if img is None:
        print(f"[-] Xato: Rasm topilmadi yoki o'qib bo'lmadi -> {image_path}")
        return
        
    print(f"\n[*] Bashorat qilinmoqda: {os.path.basename(image_path)} (Conf: {conf_thresh})...")
    results = model.predict(source=image_path, conf=conf_thresh, imgsz=640, verbose=False)
    
    result = results[0] 
    
    # Mevalarni sanash
    boxes = result.boxes
    
    fruit_count = 0
    if boxes is not None:
        fruit_count = len(boxes)
        
    print(f"[+] NATIJA: '{os.path.basename(image_path)}' dan jami {fruit_count} ta meva topildi!")
    
    # Professional Vizualizatsiya
    annotated_img = img.copy()
    
    if boxes is not None and fruit_count > 0:
        # Har bir bounding box uchun loop
        for i, box in enumerate(boxes):
            # Box koordinatalari
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Confidence score
            conf = float(box.conf[0])
            
            # To'rtburchak chizish
            color = (0, 255, 0) # Yashil
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
            
            # Obyekt markazini hisoblash va yozuv qo'shish
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            
            # Text (Index va ishonch foizi)
            text = f"#{i+1} ({conf:.2f})"
            cv2.putText(annotated_img, text, (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    # Total countni tepaga yozish
    header_text = f"Total Detected Fruits: {fruit_count}"
    cv2.rectangle(annotated_img, (20, 20), (450, 70), (0, 0, 0), -1)
    cv2.putText(annotated_img, header_text, (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    
    # Natijani saqlash
    output_filename = os.path.join(output_dir, f"pred_{os.path.basename(image_path)}")
    cv2.imwrite(output_filename, annotated_img)
    print(f"[*] Natija saqlandi: {output_filename}")
    
    return annotated_img

def predict_and_count(source_path, model_path='runs/detect/fruit_model/weights/best.pt', conf_thresh=0.25):
    """
    Rasmdagi mevalarni sanash (Object Detection). Bitta rasm yoki rasmlar papkasini qabul qiladi.
    """
    if not os.path.exists(model_path):
        print(f"[-] Xato: Model topilmadi -> {model_path}")
        print("[!] Oldin train.py ni ishga tushiring yoki model yo'lini to'g'ri ko'rsating.")
        return

    print(f"[*] Model yuklanmoqda: {model_path}")
    model = YOLO(model_path)
    
    output_dir = "predictions_output"
    os.makedirs(output_dir, exist_ok=True)
    
    if os.path.isdir(source_path):
        print(f"[*] Papka kiritildi: {source_path}. Barcha rasmlar o'qilmoqda...")
        # Papkadagi rasmlarni izlash
        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
        image_files = [os.path.join(source_path, f) for f in os.listdir(source_path) 
                       if f.lower().endswith(valid_extensions)]
        
        if not image_files:
            print(f"[-] Xato: '{source_path}' papkasida rasmlar topilmadi!")
            return
            
        print(f"[*] Jami {len(image_files)} ta rasm topildi. Qayta ishlash boshlandi...")
        for img_path in image_files:
            process_single_image(model, img_path, conf_thresh, output_dir)
            
        print(f"\n[+] Barcha rasmlar qayta ishlandi! Natijalar '{output_dir}' papkasida saqlandi.")
        
    elif os.path.isfile(source_path):
        # Faqat bitta rasm
        annotated_img = process_single_image(model, source_path, conf_thresh, output_dir)
        
        if annotated_img is not None:
            # Oynada ko'rsatish faqat bitta rasm bo'lsa
            screen_res = 1000, 800
            scale_width = screen_res[0] / annotated_img.shape[1]
            scale_height = screen_res[1] / annotated_img.shape[0]
            scale = min(scale_width, scale_height)
            window_width = int(annotated_img.shape[1] * scale)
            window_height = int(annotated_img.shape[0] * scale)
            
            resized_img = cv2.resize(annotated_img, (window_width, window_height))
            cv2.imshow("Fruit Detection & Counting", resized_img)
            print("[*] Rasmni yopish uchun istalgan tugmani bosing...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        print(f"[-] Xato: Ko'rsatilgan yo'l topilmadi -> {source_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Meva sanash va aniqlash scripti")
    parser.add_argument('--source', type=str, required=True, help="Test qilinadigan rasmning yoki papkaning yo'li")
    parser.add_argument('--model', type=str, default='runs/detect/fruit_model/weights/best.pt', help="O'qitilgan model yo'li")
    parser.add_argument('--conf', type=float, default=0.25, help="Confidence threshold (False positive larni kamaytirish uchun ko'taring, masalan 0.5)")
    
    args = parser.parse_args()
    predict_and_count(args.source, args.model, args.conf)

