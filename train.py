import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
from sklearn.metrics import classification_report, f1_score

from config import (
    DATASET_DIR,
    MODEL_PATH,
    LABELS_PATH,
    BACKBONE_NAME,
    IMG_SIZE,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_dataloaders():
    # Аугментації під реальні фото з телефону (без горизонтального віддзеркалення тексту)
    train_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomRotation(degrees=12),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(DATASET_DIR / "train", transform=train_tfms)
    val_ds = datasets.ImageFolder(DATASET_DIR / "val", transform=val_tfms)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    return train_loader, val_loader, train_ds.classes


def train():
    device = get_device()
    print(f"Використовується пристрій: {device}")

    train_loader, val_loader, classes = get_dataloaders()
    num_classes = len(classes)
    print(f"Знайдені класи ({num_classes}): {classes}")

    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)

    model = timm.create_model(BACKBONE_NAME, pretrained=True, num_classes=num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_f1 = 0.0

    for epoch in range(1, EPOCHS + 1):
        # --- TRAIN ---
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss /= len(train_loader.dataset)

        # --- VALIDATION ---
        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1).cpu().tolist()
                all_preds.extend(preds)
                all_targets.extend(labels.tolist())

        macro_f1 = f1_score(all_targets, all_preds, average="macro")
        print(f"Епоха {epoch:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Macro F1: {macro_f1:.4f}")

        if macro_f1 >= best_f1:
            best_f1 = macro_f1
            torch.save(
                {
                    "backbone": BACKBONE_NAME,
                    "img_size": IMG_SIZE,
                    "classes": classes,
                    "state_dict": model.state_dict(),
                },
                MODEL_PATH,
            )
            print(f"  -> Збережено нову найкращу модель (F1={best_f1:.4f})")

    print("\n--- Фінальний звіт на валідації ---")
    print(classification_report(all_targets, all_preds, target_names=classes, zero_division=0))


if __name__ == "__main__":
    train()