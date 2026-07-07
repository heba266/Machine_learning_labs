import torch
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
import numpy as np
import torch.nn as nn

#Converts image to tensor
transform = transforms.ToTensor()
#load dataset
mnist_dataset = datasets.MNIST(root='./data',train=True,download=True, transform=transform)
#extract data
data = mnist_dataset.data.numpy() #images (28x28)
targets = mnist_dataset.targets.numpy() #labels (0-9)
#splitting
X_train, X_temp, y_train, y_temp = train_test_split(data, targets, test_size=0.4,stratify=targets,random_state=42)
X_val, X_test, y_val, y_test = train_test_split( X_temp, y_temp,test_size=0.5, stratify=y_temp,random_state=42)
#Convert to PyTorch datasets (torch.tensor :Convert NumPy to PyTorch tensor)
train_dataset = torch.utils.data.TensorDataset( torch.tensor(X_train, dtype=torch.float32).unsqueeze(1), torch.tensor(y_train))
val_dataset = torch.utils.data.TensorDataset( torch.tensor(X_val, dtype=torch.float32).unsqueeze(1),  torch.tensor(y_val))
test_dataset = torch.utils.data.TensorDataset(  torch.tensor(X_test, dtype=torch.float32).unsqueeze(1),torch.tensor(y_test))

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
# for checking 
print(len(train_dataset))
print(len(val_dataset))
print(len(test_dataset))
for images, labels in train_loader:
    print(images.shape)
    print(labels.shape)
    break

class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()

        self.model = nn.Sequential(
            nn.Flatten(),            # 28x28 → 784
            # Input → Hidden 1
            nn.Linear(28*28, 128), nn.ReLU(),nn.Linear(128, 64),      # Hidden 1 → Hidden 2
            nn.ReLU(),nn.Linear(64, 10)        # Output (10 digits)
)

    def forward(self, x):
        return self.model(x)

model = NeuralNet()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)