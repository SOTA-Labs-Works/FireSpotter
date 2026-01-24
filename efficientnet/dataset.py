import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os
import glob

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.8, 1.2)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

class FireDataset(Dataset):
    def __init__(self, root_dir="dataset", transform=None, split='train'):

        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.root_dir = os.path.join(project_root, root_dir, split)
        self.transform = transform
        self.samples = []
        
        print(f"Ищу изображения в: {self.root_dir}")
        
        #fire=0, smoke=1, no_fire=2 (ember=0)
        classes = ['fire', 'smoke', 'no_fire']
        
        for cls_idx, cls_name in enumerate(classes):
            cls_path = os.path.join(self.root_dir, cls_name)
            print(f"Класс {cls_name}: {cls_path}")
            
            if os.path.exists(cls_path):
                img_patterns = [os.path.join(cls_path, "*.jpg"), 
                               os.path.join(cls_path, "*.png"), 
                               os.path.join(cls_path, "*.jpeg")]
                
                cls_samples = []
                for pattern in img_patterns:
                    cls_samples.extend(glob.glob(pattern))
                
                for img_path in cls_samples:
                    self.samples.append((img_path, cls_idx))
                
                print(f"Найдено {len(cls_samples)} изображений")
            else:
                print(f"Папка не найдена!")
        
        print(f"ИТОГО {split}: {len(self.samples)} изображений")
        if len(self.samples) == 0:
            raise ValueError(f"Нет изображений в {self.root_dir}! Проверьте структуру папок")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Ошибка загрузки {img_path}: {e}")
            return self.__getitem__((idx + 1) % len(self))
        
        if self.transform:
            image = self.transform(image)
        
        target = torch.zeros(3)
        if label == 0: target[0] = 1  
        elif label == 1: target[1] = 1 
        
        return image, target
