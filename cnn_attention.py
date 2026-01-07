import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

# Dataset preparation
transform = transforms.Compose([transforms.ToTensor()])
train_data = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
test_data  = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

# transform = transforms.Compose([
#     transforms.ToTensor(),
#     transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # pour les 3 canaux RGB
# ])
# train_data = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
# test_data  = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=64, shuffle=False)

# Visualize a few samples
if True:
    images, labels = next(iter(train_loader))
    plt.figure(figsize=(6,2))
    for i in range(6):
        plt.subplot(1,6,i+1)
        plt.imshow(images[i][0], cmap="gray")
        plt.axis("off")
    plt.savefig("sample_images.png")

class CNN_Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.fc = nn.Linear(32 * 7 * 7, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduction, bias=False),
            nn.ReLU(),
            nn.Linear(reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y)
        y = y.view(b, c, 1, 1)
        return x * y

class CNN_SE(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.se1 =  SEBlock(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.se2 = SEBlock(32)
        self.fc = nn.Linear(32 * 7 * 7, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.se1(x)
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = self.se2(x)
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class CNN_Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.attn1 = nn.MultiheadAttention(embed_dim=28*28, num_heads=1, bias=False)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.attn2 = nn.MultiheadAttention(embed_dim=14*14, num_heads=1, bias=False)
        self.fc = nn.Linear(32 * 7 * 7, 10)
    
    def apply_attention(self, x, attn):
        b, c, h, w = x.size()
        x = x.view(b, c, -1).permute(1, 0, 2)  # (seq_len, batch, embed_dim)
        x, _ = attn(x, x, x)
        x = x.permute(1, 0, 2).view(b, c, h, w)  # back to (batch, channels, H, W)
        return x

    def forward(self, x):
        x = F.relu(self.conv1(x))
        # x = self.apply_attention(x, self.attn1)
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = self.apply_attention(x, self.attn2)
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        return self.fc(x)

def train_model(model, epochs=20):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss/len(train_loader):.4f}")

def evaluate(model):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            preds = model(x)
            pred_labels = preds.argmax(dim=1)
            correct += (pred_labels == y).sum().item()
            total += y.size(0)
    acc = correct / total * 100
    print(f"(evaluation) Accuracy: {acc:.2f}%")
    return acc

if __name__ == "__main__":
    # model = CNN_Base()
    # print(model)
    # train_model(model, epochs=15)
    # evaluate(model)

    # se_model = CNN_SE()
    # print(se_model)
    # train_model(se_model, epochs=15)
    # evaluate(se_model)

    attn_model = CNN_Attn()
    print(attn_model)
    train_model(attn_model, epochs=15)
    evaluate(attn_model)