import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from data import ChristmasImages
from model import Network

# Cihaz
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset konumu
train_path = r"C:\Users\yasin\Desktop\DL\data\train"

# Train datasetini yükle
full_dataset = ChristmasImages(train_path, training=True)

# Train/Validation Split (%80 - %20)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

# DataLoader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

# Model
model = Network().to(device)

# ❗️İstersen önce sadece classifier eğit (features freeze)
for param in model.vgg16.features.parameters():
    param.requires_grad = False

# Son birkaç layerı açmak istersen (fine-tuning)
for param in model.vgg16.features[-5:].parameters():
    param.requires_grad = True

# Loss + Optimizer (sadece requires_grad True olanlar optimize edilsin)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

# Eğitim döngüsü
num_epochs = 5
best_val_acc = 0.0

for epoch in range(num_epochs):
    print(f"\n🚀 Epoch {epoch+1} başladı")
    # ---- TRAIN ----
    model.train()
    running_loss = 0.0
    correct, total = 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_acc = 100.0 * correct / total

    # ---- VAL ----
    model.eval()
    val_running_loss = 0.0
    val_correct, val_total = 0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            val_correct += (predicted == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_running_loss / val_total
    val_acc = 100.0 * val_correct / val_total

    print(f"Epoch {epoch+1}/{num_epochs} | "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")

    # En iyi modeli kaydet
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "model.pkl")

print(f"✅ Bitti. En iyi Val Acc: {best_val_acc:.2f}%")
print("✅ Kaydedilen model: model.pkl")
