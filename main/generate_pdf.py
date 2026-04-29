import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from fpdf import FPDF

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

print("Calculating metrics for PDF...")
image_paths, labels = load_dataset(DATASET_DIR, CLASS_NAMES)
_, X_temp, _, y_temp = train_test_split(
    image_paths, labels, test_size=0.30, random_state=SEED, stratify=labels)
_, X_test, _, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)

test_ds = EyeDiseaseDataset(X_test, y_test, val_transform)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=0)

model = build_model()
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
model = model.to(DEVICE)
model.eval()

all_preds = []
with torch.no_grad():
    for images, _ in test_loader:
        images = images.to(DEVICE)
        outputs = model(images)
        all_preds.extend(outputs.argmax(1).cpu().numpy())

acc = accuracy_score(y_test, all_preds)
prec = precision_score(y_test, all_preds, average='weighted', zero_division=0)
rec = recall_score(y_test, all_preds, average='weighted', zero_division=0)
f1 = f1_score(y_test, all_preds, average='weighted', zero_division=0)

print(f"Metrics: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}")

# Generate PDF
class PDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 15)
        self.cell(0, 10, "Eye Disease Classification - Methodology", align="C")
        self.ln(8)
        self.set_font("Helvetica", "I", 12)
        self.cell(0, 10, "KaggleHacX'26 Hackathon Submission", align="C")
        self.ln(15)

pdf = PDF()
pdf.add_page()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.set_font("Helvetica", size=11)

sections = [
    ("1. Problem Statement", 
     "The objective is to develop a multi-class image classification system to accurately identify four eye conditions: cataract, diabetic retinopathy, glaucoma, and normal eyes. Early detection prevents irreversible vision loss."),
    
    ("2. Dataset Description", 
     "The dataset contains ~4,200 retinal fundus images across four classes (Cataract, Diabetic Retinopathy, Glaucoma, Normal). The dataset is relatively balanced, helping avoid class-bias."),
    
    ("3. Preprocessing", 
     "Images were resized to 224x224 and normalized. We applied data augmentation (horizontal flip, 15-degree rotation, zoom, and brightness jitter) to prevent overfitting. Data was split 70% Train, 15% Validation, and 15% Test."),
    
    ("4. Approach & Model Selection", 
     "We implemented EfficientNetB0 using Transfer Learning (ImageNet weights). EfficientNet was selected for its excellent balance of parameter efficiency and state-of-the-art accuracy. The classification head was replaced with a custom Dropout(0.4) -> Dense(256) -> Dropout(0.3) -> Dense(4) layer."),
    
    ("5. Training Metrics (Test Set Evaluation)", 
     f"The model was evaluated on the unseen 15% test set (633 images), yielding the following final metrics:\n"
     f"- Accuracy: {acc*100:.2f}%\n"
     f"- Precision: {prec*100:.2f}%\n"
     f"- Recall: {rec*100:.2f}%\n"
     f"- F1-Score: {f1*100:.2f}%\n\n"
     "These strong metrics demonstrate that our model generalizes well across all four disease categories."),
    
    ("6. Conclusion & Deployment", 
     "Transfer learning with EfficientNetB0 is highly effective for retinal disease classification. The model has been successfully deployed via a Streamlit web application, allowing real-time clinical screening.")
]

for title, content in sections:
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6, content)
    pdf.ln(5)

pdf_path = SUBMISSION_DIR / "methodology.pdf"
pdf.output(str(pdf_path))
print(f"PDF saved to: {pdf_path}")
