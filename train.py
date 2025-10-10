import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt
from model import CNN

from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parent
# print(PROJECT_DIR) # = C:\Users\riko6\Desktop\NN course\NN\MNIST-NN


mean_grayscale = 0.1307
std_grayscale = 0.3081

# input[channel] = (input[channel] - mean_grayscale[channel]) / std_grayscale[channel]

# Define transformations for the training and testing datasets
transform = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize((mean_grayscale,), (std_grayscale,))])

# Load the MNIST dataset
train_dataset = datasets.MNIST(root = PROJECT_DIR / 'data', 
                               train = True, 
                               transform = transform, 
                               download = False)

test_dataset = datasets.MNIST(root = PROJECT_DIR / 'data', 
                              train = False, 
                              transform = transform)

# Data loaders
batch_size = 100

train_load = torch.utils.data.DataLoader(dataset = train_dataset,
                                         batch_size = batch_size,
                                         shuffle = True)

test_load = torch.utils.data.DataLoader(dataset = test_dataset,
                                        batch_size = batch_size,
                                        shuffle = False)


# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = CNN().to(device)

loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)  # Much lower learning rate + weight decay
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)  # Reduce LR every 7 epochs

# training the model
num_epochs = 15  # Increased epochs since we have lower learning rate
train_loss = []
train_accuracy = []
test_loss = []
test_accuracy = []

for epoch in range(num_epochs):
    correct = 0
    iterations = 0
    iter_loss = 0

    model.train()

    for i,(inputs, labels) in enumerate(train_load):
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        loss = loss_function(outputs, labels)
        iter_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        _, predicted = torch.max(outputs.data, 1)
        correct += (predicted == labels).sum().item()
        iterations += 1

    train_loss.append(iter_loss/iterations)
    train_accuracy.append(100 * correct / len(train_dataset))

    # testing phase
    test_lossN = 0.0
    correct = 0
    iterations = 0

    model.eval()

    for i,(inputs, labels) in enumerate(test_load):
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        loss = loss_function(outputs, labels)
        test_lossN += loss.item()

        _, predicted = torch.max(outputs.data, 1)
        correct += (predicted == labels).sum().item()
        iterations += 1

    test_loss.append(test_lossN/iterations)
    test_accuracy.append(100 * correct / len(test_dataset))

    print(f'Epoch [{epoch+1}/{num_epochs}], '
          f'Train Loss: {train_loss[-1]:.4f}, '
          f'Train Accuracy: {train_accuracy[-1]:.2f}%, '
          f'Test Loss: {test_loss[-1]:.4f}, '
          f'Test Accuracy: {test_accuracy[-1]:.2f}%')
    
    scheduler.step()  # Update learning rate
    
torch.save(model.state_dict(), PROJECT_DIR / 'model.pth')

# Plotting the training and testing loss
plt.figure(figsize=(10, 10))
plt.subplot(2, 1, 1)
plt.plot(train_loss, label='Train Loss')
plt.plot(test_loss, label='Test Loss')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(train_accuracy, label='Train Accuracy')
plt.plot(test_accuracy, label='Test Accuracy')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()