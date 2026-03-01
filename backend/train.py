# 1️⃣ imports
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from model import ColorNet
import time

# 2️⃣ Dataset class
class ColorDataset(Dataset):
    def __init__(self, black_dir, color_dir, transform=None):
        self.black_dir = black_dir
        self.color_dir = color_dir
        self.transform = transform

        # Get image file list
        self.files = os.listdir(self.black_dir)
        self.files = [f for f in self.files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filename = self.files[idx]

        gray_path = os.path.join(self.black_dir, filename)
        color_path = os.path.join(self.color_dir, filename)

        gray = Image.open(gray_path).convert("L")
        color = Image.open(color_path).convert("RGB")

        if self.transform:
            gray = self.transform(gray)
            color = self.transform(color)

        return gray, color


# 3️⃣ Setup device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 4️⃣ Transforms
transform = transforms.Compose([
    transforms.Resize((64, 64)),   # keep small for CPU
    transforms.ToTensor(),
])

# 5️⃣ Create dataset
dataset = ColorDataset(
    "../data/train_black",
    "../data/train_color",
    transform
)

print("Dataset created")
print("Total images:", len(dataset))

# 6️⃣ Create loader
loader = DataLoader(dataset, batch_size=4, shuffle=True)

print("Total batches per epoch:", len(loader))
print("Device:", device)
print("Starting training...\n")

# 7️⃣ Model
model = ColorNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = torch.nn.MSELoss()

# 8️⃣ Training loop
epochs = 20

for epoch in range(epochs):
    start_time = time.time()
    total_loss = 0

    print(f"\n===== Epoch {epoch+1}/{epochs} =====")

    for batch_idx, (gray, color) in enumerate(loader):
        gray = gray.to(device)
        color = color.to(device)

        output = model(gray)
        loss = criterion(output, color)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        print(f"Epoch {epoch+1} | Batch {batch_idx+1}/{len(loader)} | Loss: {loss.item():.4f}")

    epoch_loss = total_loss / len(loader)
    elapsed = time.time() - start_time

    print(f"\n✅ Epoch {epoch+1} Completed")
    print(f"Average Loss: {epoch_loss:.4f}")
    print(f"Time Taken: {elapsed:.2f} seconds")

torch.save(model.state_dict(), "colorizer.pth")
print("\nTraining complete ✅ Model saved as colorizer.pth")