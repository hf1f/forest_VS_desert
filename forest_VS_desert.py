import os
import cv2
import glob
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import models
from sklearn.model_selection import train_test_split

# ==========================================
# 1. Data Augmentation Configuration
# ==========================================
train_transform = A.Compose([
    A.Resize(256, 256),
    A.RandomCrop(width=224, height=224),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
    A.GaussNoise(std_limit=(10.0 / 255.0, 50.0 / 255.0), p=0.3),    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

# ==========================================
# 2. Custom Dataset Class
# ==========================================
class DesertForestDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = self.labels[idx]
        
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
            
        return image, torch.tensor(label, dtype=torch.float32)

# ==========================================
# 3. Shallow CNN Model (Train from scratch)
# ==========================================
class ShallowCNN(nn.Module):
    def __init__(self):
        super(ShallowCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# ==========================================
# 4. Transfer Learning Model (ResNet18)
# ==========================================
def get_resnet18(freeze_features=True):
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    
    if freeze_features:
        # Freeze backbone weights
        for param in model.parameters():
            param.requires_grad = False
    else:
        # Unfreeze all weights for fine-tuning
        for param in model.parameters():
            param.requires_grad = True
        
    # Modify final layer for binary classification
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 128),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(128, 1)
    )
    return model

# ==========================================
# 5. Training and Evaluation Loop
# ==========================================
def train_model(model, train_loader, val_loader, epochs, lr=0.001, is_frozen_resnet=False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    
    # Target only the classifier parameters if backbone is frozen
    if is_frozen_resnet:
        optimizer = optim.Adam(model.fc.parameters(), lr=lr)
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr)
        
    history = {'train_loss': [], 'val_acc': []}
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device).unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        history['train_loss'].append(epoch_loss)
        
        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device).unsqueeze(1)
                outputs = model(images)
                predictions = (torch.sigmoid(outputs) > 0.5).float()
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
                
        val_acc = correct / total
        history['val_acc'].append(val_acc)
        print(f"Epoch {epoch+1}/{epochs} -> Loss: {epoch_loss:.4f} | Val Acc: {val_acc:.4f}")
        
    return history

# ==========================================
# 6. Main Pipeline Execution
# ==========================================
if __name__ == '__main__':
    
    # Use raw string 'r' to prevent Windows path escaping issues
    DATA_DIR = r"C:\Users\Admin\Desktop\CV1\archive (1)\Data"
    
    class_to_idx = {'desert': 0, 'forest': 1}
    all_image_paths = []
    all_labels = []
    
    for class_name, class_idx in class_to_idx.items():
        class_folder = os.path.join(DATA_DIR, class_name)
        images = (glob.glob(os.path.join(class_folder, '*.jpg')) + 
                  glob.glob(os.path.join(class_folder, '*.JPG')) + 
                  glob.glob(os.path.join(class_folder, '*.png')) + 
                  glob.glob(os.path.join(class_folder, '*.jpeg')))
        
        for img_path in images:
            all_image_paths.append(img_path)
            all_labels.append(class_idx)
            
    print(f"Total images found: {len(all_image_paths)}")
    
    if len(all_image_paths) == 0:
        print("🔴 Error: No images found! Check path and files.")
    else:
        # Balanced 80/20 train/val split
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            all_image_paths, all_labels, test_size=0.20, random_state=42, stratify=all_labels
        )
        
        print(f"Training images: {len(train_paths)} | Validation images: {len(val_paths)}")
        
        train_dataset = DesertForestDataset(train_paths, train_labels, transform=train_transform)
        val_dataset   = DesertForestDataset(val_paths, val_labels, transform=val_transform)
        
        train_loader  = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
        val_loader    = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
        
        # 1. Train Shallow CNN (2 Epochs)
        print("\n--- [1] Training Shallow CNN from Scratch (2 Epochs) ---")
        scratch_model = ShallowCNN()
        scratch_history = train_model(scratch_model, train_loader, val_loader, epochs=2, is_frozen_resnet=False)
        
        # 2. Train Frozen ResNet18 (15 Epochs)
        print("\n--- [2] Training Frozen ResNet18 (15 Epochs) ---")
        frozen_resnet = get_resnet18(freeze_features=True)
        frozen_history = train_model(frozen_resnet, train_loader, val_loader, epochs=15, is_frozen_resnet=True)
        
        # 3. Train Unfrozen ResNet18 - Fine-Tuning (15 Epochs)
        # Lower learning rate (0.0001) protects pre-trained weights from destroying
        print("\n--- [3] Training Unfrozen ResNet18 (15 Epochs) ---")
        unfrozen_resnet = get_resnet18(freeze_features=False)
        unfrozen_history = train_model(unfrozen_resnet, train_loader, val_loader, epochs=15, lr=0.0001, is_frozen_resnet=False)
        
        # ==========================================
        # 7. Visualization & Performance Comparison
        # ==========================================
        plt.figure(figsize=(14, 6))
        
        # Plot Loss Curves
        plt.subplot(1, 2, 1)
        plt.plot(range(1, 3), scratch_history['train_loss'], label='Shallow CNN (2 epochs)', color='red', marker='o')
        plt.plot(range(1, 16), frozen_history['train_loss'], label='Frozen ResNet18 (15 epochs)', color='blue', marker='s')
        plt.plot(range(1, 16), unfrozen_history['train_loss'], label='Unfrozen ResNet18 (15 epochs)', color='green', marker='^')
        plt.title('Training Loss Comparison')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        
        # Plot Accuracy Curves
        plt.subplot(1, 2, 2)
        plt.plot(range(1, 3), scratch_history['val_acc'], label='Shallow CNN (2 epochs)', color='red', marker='o')
        plt.plot(range(1, 16), frozen_history['val_acc'], label='Frozen ResNet18 (15 epochs)', color='blue', marker='s')
        plt.plot(range(1, 16), unfrozen_history['val_acc'], label='Unfrozen ResNet18 (15 epochs)', color='green', marker='^')
        plt.title('Validation Accuracy Comparison')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.tight_layout()
        plt.show()