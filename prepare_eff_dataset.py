import os
import shutil
from pathlib import Path
import glob

def prepare_dataset():
    
    dataset_root = r"data\fire_dataset\data"  
    output_root = r"dataset"
    splits = ['train', 'val']
    
    for split in splits:
        img_dir = os.path.join(dataset_root, split, "images")
        label_dir = os.path.join(dataset_root, split, "labels")
        
        if not os.path.exists(img_dir):
            print(f" {img_dir} не найден!")
            continue
        
        for cls in ['fire', 'smoke', 'no_fire']:
            os.makedirs(os.path.join(output_root, split, cls), exist_ok=True)
        
        fire_cnt, smoke_cnt, nofire_cnt = 0, 0, 0
        
        img_files = glob.glob(os.path.join(img_dir, "*.jpg")) + \
                    glob.glob(os.path.join(img_dir, "*.png"))
        
        print(f" Обрабатываю {split}: {len(img_files)} изображений...")
        
        for img_path in img_files:
            base_name = Path(img_path).stem
            label_path = os.path.join(label_dir, f"{base_name}.txt")
            
            if not os.path.exists(label_path) or os.path.getsize(label_path) == 0:
                shutil.copy(img_path, os.path.join(output_root, split, "no_fire"))
                nofire_cnt += 1
            else:
                has_fire, has_smoke = False, False
                with open(label_path, 'r') as f:
                    for line in f:
                        cls_id = int(line.strip().split()[0])
                        if cls_id == 1: has_fire = True
                        elif cls_id == 0: has_smoke = True
                
                if has_fire:
                    shutil.copy(img_path, os.path.join(output_root, split, "fire"))
                    fire_cnt += 1
                elif has_smoke:
                    shutil.copy(img_path, os.path.join(output_root, split, "smoke"))
                    smoke_cnt += 1
        
        print(f" {split}: fire={fire_cnt} | smoke={smoke_cnt} | no_fire={nofire_cnt}")
    
    print("\n Датасет готов! Папка dataset\ содержит классы для EfficientNet")

if __name__ == "__main__":
    prepare_dataset()
