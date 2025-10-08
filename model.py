import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt


class CNN(nn.Module):
    def __init__(self, ):
        super(CNN, self).__init__()
        # same padding = (kernel_size - 1) / 2
        self.cnn1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, stride=1, padding=1)
        # the output size of each feature map = (input_size - kernel_size + 2*padding) / stride + 1 = (28 - 3 + 2*1) / 1 + 1 = 28
        self.batchnorm1 = nn.BatchNorm2d(8)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2)
        # the output size of each feature map = (input_size - kernel_size) / stride + 1 = (28 - 2) / 2 + 1 = 14
        # padding = (5 - 1) / 2 = 2
        self.cnn2 = nn.Conv2d(in_channels=8, out_channels=32, kernel_size=5, stride=1, padding=2)
        self.batchnorm2 = nn.BatchNorm2d(32)
        # flattening the 32 feature maps: 7 * 7 * 32 = 1568
        self.fc1 = nn.Linear(32 * 7 * 7, 600)
        self.dropout = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(600, 10)

    def forward(self, x):
        # CNN layers
        out = self.cnn1(x)
        out = self.batchnorm1(out)
        out = self.relu(out)
        out = self.maxpool(out)
        out = self.cnn2(out)
        out = self.batchnorm2(out)
        out = self.relu(out)
        out = self.maxpool(out)
        # flattening the 32 feature maps
        out = out.view(-1, 32 * 7 * 7)  # flattening
        # FC layers
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out
