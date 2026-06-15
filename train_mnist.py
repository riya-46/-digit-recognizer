import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using Device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ─────────────────────────────────────────
# HYPERPARAMETERS
# ─────────────────────────────────────────
BATCH_SIZE    = 128
LEARNING_RATE = 0.001
EPOCHS        = 20          # ← doubled; early stopping will guard against overfit

# ─────────────────────────────────────────
# DATA — augmented training transform
# ─────────────────────────────────────────
# Key fix: RandomAffine teaches the model that digits can be
# slightly rotated, shifted, or scaled — exactly what happens
# when someone draws or photographs a digit in real life.

train_transform = transforms.Compose([
    transforms.RandomRotation(15),                        # ±15° rotation
    transforms.RandomAffine(
        degrees=0,
        translate=(0.15, 0.15),                           # up to 15% shift
        scale=(0.85, 1.15)                                # ±15% zoom
    ),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Validation/test: NO augmentation — evaluate on clean data
eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

full_train_dataset = datasets.MNIST(
    root="./data", train=True, download=True,
    transform=train_transform
)

test_dataset = datasets.MNIST(
    root="./data", train=False, download=True,
    transform=eval_transform
)

train_size = int(0.8 * len(full_train_dataset))
val_size   = len(full_train_dataset) - train_size
train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])

# Override val transform — val_dataset wraps the augmented dataset,
# so we patch it to use clean transforms for honest validation
val_dataset.dataset.transform = eval_transform

print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)


# ─────────────────────────────────────────
# IMPROVED CNN
# ─────────────────────────────────────────
# Changes vs original:
#   • BatchNorm after every conv → stable, faster training
#   • Dropout(0.5) before final linear → prevents overfitting
#   • Extra conv block (3 conv layers instead of 2) → richer features
#   • Larger fc hidden dim (256 instead of 128)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_layers = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 28→14
            nn.Dropout2d(0.25),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 14→7
            nn.Dropout2d(0.25),
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


model = CNN().to(device)
print(model)

# ─────────────────────────────────────────
# LOSS, OPTIMIZER, SCHEDULER
# ─────────────────────────────────────────
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # label smoothing → less overconfident

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

# ReduceLROnPlateau: halve LR if val loss stalls for 3 epochs
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=3
)

if __name__ == "__main__":

    # ─────────────────────────────────────────
    # TRAINING LOOP with early stopping
    # ─────────────────────────────────────────
    best_val_loss   = float("inf")
    patience_count  = 0
    EARLY_STOP_PAT  = 5

    train_losses, val_losses         = [], []
    train_accuracies, val_accuracies = [], []

    for epoch in range(EPOCHS):

        # ── TRAIN ──
        model.train()
        running_loss, correct, total = 0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted  = torch.max(outputs, 1)
            correct      += (predicted == labels).sum().item()
            total        += labels.size(0)

        train_loss = running_loss / len(train_loader)
        train_acc  = 100 * correct / total
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)

        # ── VALIDATE ──
        model.eval()
        val_loss_sum, val_correct, val_total = 0, 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs        = model(images)
                loss           = criterion(outputs, labels)
                val_loss_sum  += loss.item()
                _, predicted   = torch.max(outputs, 1)
                val_correct   += (predicted == labels).sum().item()
                val_total     += labels.size(0)

        val_loss = val_loss_sum / len(val_loader)
        val_acc  = 100 * val_correct / val_total
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        scheduler.step(val_loss)

        print(
            f"Epoch [{epoch+1:02d}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
        )

        # ── Save best checkpoint ──
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            torch.save(model.state_dict(), "mnist_cnn.pth")
            print(f"  ✓ Best model saved (val_loss={val_loss:.4f})")
        else:
            patience_count += 1
            if patience_count >= EARLY_STOP_PAT:
                print(f"\nEarly stopping at epoch {epoch+1} — no val improvement for {EARLY_STOP_PAT} epochs.")
                break

    # ─────────────────────────────────────────
    # TEST on best saved model
    # ─────────────────────────────────────────
    model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
    model.eval()

    test_correct, test_total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            _, predicted   = torch.max(model(images), 1)
            test_correct  += (predicted == labels).sum().item()
            test_total    += labels.size(0)

    test_acc = 100 * test_correct / test_total
    print("\n" + "=" * 50)
    print(f"Final Test Accuracy: {test_acc:.2f}%")
    print("=" * 50)
    print("Model saved to mnist_cnn.pth")