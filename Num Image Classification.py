import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import matplotlib.pyplot as plt


from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parent
print(PROJECT_DIR) # = C:\Users\riko6\Desktop\NN course\NN\MNIST-NN


# Define normalization parameters for grayscale images (dunnot know why these values)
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
                               download = True)

test_dataset = datasets.MNIST(root = PROJECT_DIR / 'data', 
                              train = False, 
                              transform = transform)


# ------------ IGNORE ------------
# random_img = train_dataset[20][0].numpy() * std_grayscale + mean_grayscale
# plt.imshow(random_img.reshape(28, 28), cmap='gray')
# plt.title(f'Sample MNIST Image - Label: {train_dataset[20][1]}')
# # plt.show()  
# ------------ IGNORE ------------


batch_size = 100

# Data loaders for training and testing datasets
train_loader = torch.utils.data.DataLoader(dataset = train_dataset,
                                           batch_size = batch_size,
                                           shuffle = True)

test_loader = torch.utils.data.DataLoader(dataset = test_dataset,
                                          batch_size = batch_size,
                                          shuffle = False)
