import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt
from model import CNN

from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parent
print(PROJECT_DIR) # = C:\Users\riko6\Desktop\NN course\NN\MNIST-NN

# Use same normalization as training
mean_grayscale = 0.1307
std_grayscale = 0.3081
transform = transforms.Compose([transforms.ToTensor(),
                                transforms.Normalize((mean_grayscale,), (std_grayscale,))])

model = CNN()
model.load_state_dict(torch.load(PROJECT_DIR / 'model.pth', map_location='cpu'))
model.eval()

test_dataset = datasets.MNIST(root=PROJECT_DIR / 'data', train=False, transform=transform)

number = 15

img = test_dataset[number][0].resize_(1, 1, 28, 28)
label = test_dataset[number][1]

output = model(img)
_, predicted = torch.max(output.data, 1)
print(f'Predicted: {predicted.item()}, Actual: {label}')