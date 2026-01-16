import torch

from torchvision import transforms
from torchvision.datasets import CIFAR10

from simple_unet import SimpleUnet

# Load CIFAR-10 dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])

train_dataset = CIFAR10(root="./data", train=True, download=True, transform=transform)
test_dataset = CIFAR10(root="./data", train=False, download=True, transform=transform)
print(f"Number of training samples: {len(train_dataset)}")
print(f"Number of test samples: {len(test_dataset)}")

batch_size = 8
num_workers = 2

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# Example of iterating through the datasets
for batch_images, batch_labels in train_loader:
    print(f"Train batch of images shape: {batch_images.shape}")
    print(f"Train batch of labels shape: {batch_labels.shape}")
    break  # Just to demonstrate, we break after the first batch

for batch_images, batch_labels in test_loader:
    print(f"Test batch of images shape: {batch_images.shape}")
    print(f"Test batch of labels shape: {batch_labels.shape}")
    break  # Just to demonstrate, we break after the first batch


simple_unet = SimpleUnet()
print(simple_unet)
