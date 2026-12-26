import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils import data
from torch.utils import data
from torchvision.datasets import MNIST
from torchvision import transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"  
print(f"Using {device} device") 

transform = transforms.ToTensor()

train_dataset = MNIST(
                      root='data', 
                      train=True,
                      download=True, 
                      transform=transform
                      )

test_dataset = MNIST(
                     root='data',
                     train=False,
                     download=True,
                     transform=transform
                     ) 

train_loader = DataLoader(
    train_dataset, 
    batch_size=64, 
    shuffle=True
)

test_loader = DataLoader(
    test_dataset, 
    batch_size=64, 
    shuffle=False
)

class DigitModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(28*28, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)

    
model = DigitModel().to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 5

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images = images.view(images.size(0), -1).to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss:.4f}")

model.eval()
correct = 0 
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.view(images.size(0), -1).to(device)
        labels = labels.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = 100 * correct / total
print(f"Accuracy on test set: {accuracy:.2f}%")

index = 0
images, true_label = test_dataset[index]

plt.imshow(images.squeeze(), cmap='gray')
plt.title(f"Actual Label: {true_label}")
plt.axis('off')
plt.show()


image_flat = images.view(1, -1).to(device)

with torch.no_grad():
    output = model(image_flat)
    predicted_label = output.argmax(dim=1).item()

print("User picked image index", index)
print("Actual Label", true_label)
print("Model Prediction", predicted_label)