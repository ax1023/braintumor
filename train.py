import torch 
from torch import nn
import matplotlib.pyplot as plt
import torch.optim as optim
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from unet import UNet
from dataset import MyDataset
from load import Loader
from plot import Plot
from evaluator import Evaluator

images_dir = "brainseg/images"
masks_dir = "brainseg/masks"

loader = Loader(images_dir, masks_dir)
images, masks = loader.load()
X_train, X_val, X_test, y_train, y_val, y_test = loader.get_train_test_split(images, masks, ratio=0.15)

train_transform = A.Compose([
    A.Resize(128, 128),
    ToTensorV2()
])

val_transform = A.Compose([
    A.Resize(128, 128),
    ToTensorV2()
])

train_dataset = MyDataset(X_train, y_train, transform=train_transform)
val_dataset = MyDataset(X_val, y_val, transform=val_transform)
test_dataset = MyDataset(X_test, y_test, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)

bce = nn.BCEWithLogitsLoss()

optimizer = optim.Adam(model.parameters(), lr=0.0001)

def iou(gt, pred, ths=0.5):
    gt = (gt > ths).float()
    pred = (pred > ths).float()
    ints = (gt * pred).sum()
    un = gt.sum() + pred.sum() - ints + 1e-6
    iou = (ints + 1e-6) / un
    return iou.item()

def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=50):
    best_iou = 0
    patience = 10
    patience_counter = 0
    train_losses, val_losses, val_ious = [], [], []

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        for image, mask in train_loader:
            image, mask = image.to(device), mask.to(device)
            optimizer.zero_grad()
            output = model(image)
            loss = criterion(output, mask)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_losses.append(train_loss / len(train_loader))

        model.eval()
        val_loss = 0
        val_iou = 0
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(device), mask.to(device)
                output = model(img)
                loss = criterion(output, mask)
                val_loss += loss.item()
                val_iou += iou(torch.sigmoid(output), mask)
            val_losses.append(val_loss / len(val_loader))
            val_iou /= len(val_loader)
            val_ious.append(val_iou)

            print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}, Val IoU: {val_iou:.4f}')
            if val_iou > best_iou:
                best_iou = val_iou
                torch.save(model.state_dict(), "best_model.pth")
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print("Early stopping")
                    break

    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

model.load_state_dict(torch.load("best_model.pth", map_location=torch.device('cpu')))
model.eval()
plot = Plot(model, test_dataset, device)
plot.plot_single_pred(89)