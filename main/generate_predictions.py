import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42
NUM_CLASSES = 4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATASET_DIR = PROJECT_DIR.parent
SUBMISSION_DIR = PROJECT_DIR / "submission"
MODEL_PATH = PROJECT_DIR / "models" / "best_model.pth"

CLASS_NAMES = sorted([d for d in os.listdir(DATASET_DIR)
                      if (DATASET_DIR / d).is_dir() and d != 'project'])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class EyeDiseaseDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
        except Exception:
            img = Image.new('RGB', (IMG_SIZE, IMG_SIZE), (0, 0, 0))
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

def load_dataset(dataset_dir, class_names):
    image_paths, labels = [], []
    for idx, cls in enumerate(class_names):
        cls_dir = dataset_dir / cls
        for fname in os.listdir(cls_dir):
            fpath = cls_dir / fname
            try:
                with Image.open(fpath) as img:
                    img.verify()
                image_paths.append(str(fpath))
                labels.append(idx)
            except Exception:
                continue
    return image_paths, labels

def build_model():
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, NUM_CLASSES),
    )
    return model

print("Loading dataset and splitting...")
image_paths, labels = load_dataset(DATASET_DIR, CLASS_NAMES)
X_train, X_temp, y_train, y_temp = train_test_split(
    image_paths, labels, test_size=0.30, random_state=SEED, stratify=labels)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)

test_ds = EyeDiseaseDataset(X_test, y_test, val_transform)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=0)

print("Loading model...")
model = build_model()
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
model = model.to(DEVICE)
model.eval()

print("Running inference...")
all_preds = []
with torch.no_grad():
    for images, _ in test_loader:
        images = images.to(DEVICE)
        outputs = model(images)
        all_preds.extend(outputs.argmax(1).cpu().numpy())

image_names = [Path(p).name for p in X_test]
predicted_labels = [CLASS_NAMES[i] for i in all_preds]

df = pd.DataFrame({'image_name': image_names, 'predicted_label': predicted_labels})
csv_path = SUBMISSION_DIR / "solution_teamname.csv"
df.to_csv(csv_path, index=False)
print(f"DONE! Submission CSV saved: {csv_path} ({len(df)} predictions)")
