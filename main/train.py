"""
Eye Disease Classification - Training Pipeline (PyTorch)
KaggleHacX'26 Hackathon Submission
Models: EfficientNetB0, ResNet50, Custom CNN
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_score, recall_score, f1_score)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42
NUM_CLASSES = 4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATASET_DIR = PROJECT_DIR.parent
MODELS_DIR = PROJECT_DIR / "models"
SUBMISSION_DIR = PROJECT_DIR / "submission"
PLOTS_DIR = PROJECT_DIR / "plots"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)

CLASS_NAMES = sorted([d for d in os.listdir(DATASET_DIR)
                      if (DATASET_DIR / d).is_dir() and d != 'project'])
print(f"Device: {DEVICE}")
print(f"Detected classes: {CLASS_NAMES}")


# ============================================================
# DATASET
# ============================================================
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
            # Return a black image on error
            img = Image.new('RGB', (IMG_SIZE, IMG_SIZE), (0, 0, 0))
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def load_dataset(dataset_dir, class_names):
    """Load image paths and labels, skipping corrupted files."""
    image_paths, labels = [], []
    corrupted = 0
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
                corrupted += 1
    print(f"Loaded {len(image_paths)} images, skipped {corrupted} corrupted files.")
    return image_paths, labels


# ============================================================
# TRANSFORMS
# ============================================================
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.RandomAffine(0, scale=(0.9, 1.1)),  # zoom
    transforms.ColorJitter(brightness=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ============================================================
# MODEL BUILDERS
# ============================================================
def build_efficientnet():
    """EfficientNetB0 with transfer learning."""
    model = models.efficientnet_b0(weights='IMAGENET1K_V1')
    # Freeze base layers
    for param in model.features.parameters():
        param.requires_grad = False
    # Replace classifier
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, NUM_CLASSES),
    )
    return model


def build_resnet50():
    """ResNet50 with transfer learning."""
    model = models.resnet50(weights='IMAGENET1K_V1')
    for param in model.parameters():
        param.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, NUM_CLASSES),
    )
    return model


class CustomCNN(nn.Module):
    """Custom CNN baseline."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            *self._block(3, 32),
            *self._block(32, 64),
            *self._block(64, 128),
            *self._block(128, 256),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, NUM_CLASSES),
        )

    def _block(self, in_c, out_c):
        return [
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
        ]

    def forward(self, x):
        return self.classifier(self.features(x))


# ============================================================
# TRAINING
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


def train_model(model, train_loader, val_loader, model_name, epochs=EPOCHS):
    """Train with early stopping and LR scheduling."""
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=3)

    history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
    best_val_acc = 0
    patience, patience_counter = 5, 0
    save_path = MODELS_DIR / f"{model_name}.pth"

    print(f"\n{'='*50}")
    print(f"Training {model_name} ({epochs} epochs)")
    print(f"{'='*50}")

    for epoch in range(epochs):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        scheduler.step(val_loss)

        history['loss'].append(train_loss)
        history['accuracy'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch+1:2d}/{epochs} | "
              f"Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f} | "
              f"LR: {lr:.1e} | {elapsed:.0f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    # Load best weights
    model.load_state_dict(torch.load(save_path, weights_only=True))
    print(f"  Best val accuracy: {best_val_acc:.4f}")
    return model, history


def finetune_model(model, train_loader, val_loader, model_name):
    """Unfreeze and fine-tune with lower LR."""
    for param in model.parameters():
        param.requires_grad = True
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-5)

    print(f"\n--- Fine-tuning {model_name} (5 epochs, lr=1e-5) ---")
    best_val_acc = 0
    save_path = MODELS_DIR / f"{model_name}.pth"
    ft_history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}

    for epoch in range(5):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        ft_history['loss'].append(train_loss)
        ft_history['accuracy'].append(train_acc)
        ft_history['val_loss'].append(val_loss)
        ft_history['val_accuracy'].append(val_acc)

        print(f"  FT Epoch {epoch+1}/5 | "
              f"Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, weights_only=True))
    return model, ft_history


# ============================================================
# EVALUATION & PLOTTING
# ============================================================
@torch.no_grad()
def get_predictions(model, loader):
    model.eval()
    all_preds, all_probs = [], []
    for images, _ in loader:
        images = images.to(DEVICE)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        all_preds.extend(outputs.argmax(1).cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
    return np.array(all_preds), np.array(all_probs)


def evaluate_and_report(model, test_loader, y_test, class_names, model_name):
    y_pred, y_pred_probs = get_predictions(model, test_loader)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    print(f"\n--- {model_name} Results ---")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(f'{model_name} - Confusion Matrix')
    ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')
    plt.tight_layout()
    fig.savefig(str(PLOTS_DIR / f"{model_name}_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    return {'name': model_name, 'accuracy': acc, 'precision': prec,
            'recall': rec, 'f1_score': f1, 'y_pred': y_pred}


def plot_history(history, model_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history['accuracy'], label='Train')
    ax1.plot(history['val_accuracy'], label='Val')
    ax1.set_title(f'{model_name} - Accuracy'); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(history['loss'], label='Train')
    ax2.plot(history['val_loss'], label='Val')
    ax2.set_title(f'{model_name} - Loss'); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(str(PLOTS_DIR / f"{model_name}_training_curves.png"), dpi=150)
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 60)
    print("  Eye Disease Classification - KaggleHacX'26")
    print("=" * 60)

    # 1. Load data
    print("\n[1/7] Loading dataset...")
    image_paths, labels = load_dataset(DATASET_DIR, CLASS_NAMES)
    print("\n--- Class Distribution ---")
    for idx, name in enumerate(CLASS_NAMES):
        print(f"  {name}: {sum(1 for l in labels if l == idx)} images")

    # 2. Split
    print("\n[2/7] Splitting data (70/15/15)...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths, labels, test_size=0.30, random_state=SEED, stratify=labels)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)
    print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # 3. DataLoaders
    train_ds = EyeDiseaseDataset(X_train, y_train, train_transform)
    val_ds = EyeDiseaseDataset(X_val, y_val, val_transform)
    test_ds = EyeDiseaseDataset(X_test, y_test, val_transform)

    num_workers = 0  # Windows compatibility
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=num_workers)

    # 4. Train all models
    print("\n[3/7] Training models...")
    all_results = []

    model_builders = [
        ("EfficientNetB0", build_efficientnet),
        ("ResNet50", build_resnet50),
        ("CustomCNN", lambda: CustomCNN()),
    ]

    for model_name, builder in model_builders:
        model = builder()
        model, history = train_model(model, train_loader, val_loader, model_name)

        # Fine-tune pretrained models
        if model_name != "CustomCNN":
            model, ft_hist = finetune_model(model, train_loader, val_loader, model_name)
            for k in history:
                history[k].extend(ft_hist[k])

        plot_history(history, model_name)

        print(f"\n[5/7] Evaluating {model_name}...")
        result = evaluate_and_report(model, test_loader, y_test, CLASS_NAMES, model_name)
        result['model'] = model
        all_results.append(result)

    # 5. Model comparison
    print("\n[6/7] Model Comparison:")
    print(f"{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 68)
    for r in all_results:
        print(f"{r['name']:<20} {r['accuracy']:<12.4f} {r['precision']:<12.4f} "
              f"{r['recall']:<12.4f} {r['f1_score']:<12.4f}")

    best = max(all_results, key=lambda r: r['f1_score'] + r['accuracy'])
    print(f"\n★ Best model: {best['name']} (F1={best['f1_score']:.4f}, Acc={best['accuracy']:.4f})")

    # Save best model
    import shutil
    src = MODELS_DIR / f"{best['name']}.pth"
    dst = MODELS_DIR / "best_model.pth"
    shutil.copy2(src, dst)
    print(f"  Best model saved to: {dst}")

    # Save results JSON
    results_json = [{k: v for k, v in r.items() if k not in ('y_pred', 'model')}
                    for r in all_results]
    with open(PROJECT_DIR / "results.json", 'w') as f:
        json.dump(results_json, f, indent=2)

    # 6. Generate submission CSV
    print("\n[7/7] Generating submission CSV...")
    image_names = [Path(p).name for p in X_test]
    predicted_labels = [CLASS_NAMES[i] for i in best['y_pred']]
    df = pd.DataFrame({'image_name': image_names, 'predicted_label': predicted_labels})
    csv_path = SUBMISSION_DIR / "solution_teamname.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Submission CSV saved: {csv_path} ({len(df)} predictions)")

    print("\n" + "=" * 60)
    print("  ✓ Training Complete! All files generated.")
    print("=" * 60)


if __name__ == "__main__":
    main()
