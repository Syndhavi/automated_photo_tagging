import os
import cv2
from PIL import Image
import json
from ultralytics import YOLO
from transformers import BlipProcessor, BlipForConditionalGeneration

# ------------------ Setup ------------------
# Folder containing images
IMAGE_FOLDER = "images"

# Load YOLOv8 model (object detection)
yolo_model = YOLO("yolov8n.pt")  # lightweight model

# Load BLIP model (image captioning)
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# Data to save
all_photo_data = []

# ------------------ Processing ------------------
for filename in os.listdir(IMAGE_FOLDER):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        path = os.path.join(IMAGE_FOLDER, filename)

        print(f"Processing {filename}...")

        # --- Object Detection ---
        img_cv2 = cv2.imread(path)
        results = yolo_model(img_cv2)
        tags = []
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                cls_name = yolo_model.names[cls_id]
                tags.append(cls_name)
        tags = list(set(tags))  # remove duplicates

        # --- Image Captioning ---
        img_pil = Image.open(path)
        inputs = processor(images=img_pil, return_tensors="pt")
        out = caption_model.generate(**inputs)
        caption = processor.decode(out[0], skip_special_tokens=True)
        caption_tags = caption.lower().split()  # simple word-based tags

        # --- Combine tags ---
        final_tags = list(set(tags + caption_tags))

        # --- Print nicely ---
        print(f"Detected objects: {tags}")
        print(f"Caption: {caption}")
        print(f"Final tags: {final_tags}\n")

        # --- Save for JSON ---
        all_photo_data.append({
            "image": filename,
            "tags": final_tags,
            "caption": caption
        })

# ------------------ Save JSON ------------------
with open("tags.json", "w") as f:
    json.dump(all_photo_data, f, indent=4)

print("✅ All results saved in tags.json")
