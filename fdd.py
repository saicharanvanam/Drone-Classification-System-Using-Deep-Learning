
import os
import cv2
import yaml
from ultralytics import YOLO
import splitfolders
from tqdm import tqdm



base_dir = r"C:\BirdVsDrone"
input_folder = base_dir  
output_folder = os.path.join(base_dir, "BirdVsDrone_YOLO")
yaml_path = os.path.join(base_dir, "drone_bird.yaml")


def enhance_and_resize_images(folder_path, target_size=(224, 224)):
    print(f"\n Enhancing & resizing images in: {folder_path}")
    for subfolder in ["Birds", "Drones"]:
        sub_dir = os.path.join(folder_path, subfolder)
        if not os.path.exists(sub_dir):
            continue

        for file in tqdm(os.listdir(sub_dir), desc=f"Processing {subfolder}"):
            if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                img_path = os.path.join(sub_dir, file)
                img = cv2.imread(img_path)

                if img is None:
                    continue



                img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)

                
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l = clahe.apply(l)
                lab = cv2.merge((l, a, b))
                enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        
                enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)

                cv2.imwrite(img_path, enhanced)

enhance_and_resize_images(base_dir)


if not os.path.exists(output_folder):
    print("\n Creating train/val/test split...")
    splitfolders.ratio(
        input_folder,
        output=output_folder,
        seed=1337,
        ratio=(0.7, 0.2, 0.1)
    )
else:
    print("\n Dataset split folder already exists.")


data_yaml = {
    'path': output_folder,
    'train': 'train',
    'val': 'val',
    'test': 'test',
    'names': ['Bird', 'Drone']
}

with open(yaml_path, 'w') as f:
    yaml.dump(data_yaml, f)
print(f"\n YAML created at: {yaml_path}")


print("\n Starting YOLOv8 Training...\n")

model = YOLO("yolov8n-cls.pt")  

model.train(
    data=output_folder,
    epochs=15,
    imgsz=224,
    batch=8,
    project=os.path.join(base_dir, "runs"),
    name="bird_drone_enhanced"
)

print("\n Training complete! Check 'runs/bird_drone_enhanced' for results.\n")


trained_model_path = os.path.join(base_dir, "runs", "bird_drone_enhanced", "weights", "best.pt")
model = YOLO(trained_model_path)
print(f" Using model: {trained_model_path}")


test_dir = os.path.join(output_folder, "test")
print(f"\n Checking test folder: {test_dir}")

if os.path.exists(test_dir) and any(fname.lower().endswith(('.jpg', '.png', '.jpeg')) for fname in os.listdir(test_dir)):
    print("Test images found. Running inference...")
    results = model.predict(source=test_dir, show=True)
    print(" Inference complete. Check 'runs/predict-cls'.")
else:
    print(" No test images found. Using sample image instead...")
    sample_img = None
    for subfolder in ["Birds", "Drones"]:
        folder_path = os.path.join(base_dir, subfolder)
        if os.path.exists(folder_path):
            for fname in os.listdir(folder_path):
                if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                    sample_img = os.path.join(folder_path, fname)
                    break
        if sample_img:
            break

    if sample_img:
        print(f"📸 Using sample image: {sample_img}")
        results = model.predict(source=sample_img, show=True)
        print(" Sample inference complete.")
    else:
        print(" No image found anywhere. Please add .jpg or .png images.")

print("\n All tasks completed successfully!\n")
