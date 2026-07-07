import torch
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt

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
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01) # stockastic gradient decent

def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.train()  #recursive step
    train_loss, correct = 0,0
    for batch, (X,y) in enumerate(dataloader):
        prediction = model(X)  #outputs raw prediction (logit), with dim ->[64,10] the predictions for a batch
        loss = loss_fn(prediction,y)

        #back probagation : 
        loss.backward()  #calculate gradients
        optimizer.step()  #update wheights using gradients
        optimizer.zero_grad()   #resets gradients as pytorch acculates them

        train_loss += loss.item()
        correct += (prediction.argmax(1) == y).type(torch.float).sum().item()

        if batch %100 == 0:  #every hundred batch
            loss,current = loss.item(), (batch+1)*len(X)  
            print(f"loss:{loss:>7f} , ({current:>5d} / {size:>5d})")  #to show the progress
    train_loss /= num_batches
    correct /= size
    return train_loss, correct

def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()  #switches to eval mode where dropout nuorons are off and run parameters are not updated (like wights)
    test_loss, correct = 0,0

    with torch.no_grad():  #do not need to store computations for gradient
        for X,y in dataloader:
            prediction = model(X)
            test_loss += loss_fn(prediction, y).item()
            #argmax(1) , gets the index of the largest number in dim1, sum:sums all correct prediction in the batch
            correct += (prediction.argmax(1) == y).type(torch.float).sum().item()  

    test_loss /= num_batches
    correct /= size       
    print(f"Test error : \n Aacuracy : {(100*correct):>0.1f}%, Avg loss : ({test_loss:>8f})\n")
    return test_loss, correct

def validate(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()  
    validate_loss, correct = 0,0

    with torch.no_grad():  
        for X,y in dataloader:
            prediction = model(X)
            validate_loss += loss_fn(prediction, y).item()
            correct += (prediction.argmax(1) == y).type(torch.float).sum().item()  

    validate_loss /= num_batches
    correct /= size       
    print(f"Validate error : \n Acuracy : {(100*correct):>0.1f}%, Avg loss : ({validate_loss:>8f})\n")
    return validate_loss, correct

train_losses, train_accs = [], []
validate_losses, validate_accs = [], []


#epochs 
epochs = 5
for epoch in range(epochs):
    print(f"Epoch {epoch+1}\n--------------------------")

    train_loss, train_acc = train(train_loader, model, loss_fn, optimizer)
    test(test_loader, model, loss_fn)
    validate_loss, validate_acc = validate(val_loader, model, loss_fn)

    train_losses.append(train_loss)
    train_accs.append(train_acc)
    validate_losses.append(validate_loss)
    validate_accs.append(validate_acc)


plt.plot(train_losses, label="Train Loss")
plt.plot(validate_losses, label="Val Loss")
plt.legend()
plt.show()

plt.plot(train_accs, label="Train Accuracy")
plt.plot(validate_accs, label="Val Accuracy")
plt.legend()
plt.show()

print("Done! ^^")

