import torch

from torchvision import transforms
from torchvision.datasets import CIFAR10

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


class SimpleUnet(torch.nn.Module):
    """
        A simple U-Net architecture for diffusion.
        Based on the original U-Net paper:
        https://arxiv.org/abs/1505.04597
    """

    def __init__(self):
        super(SimpleUnet, self).__init__()

        # Encoder
        self.encoder1 = torch.nn.Sequential(
            # Conv block 1
            torch.nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Bottleneck
        self.bottleneck = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            torch.nn.ReLU(),
        )

        # Decoder
        self.up1_convtransp = torch.nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.up1_block = torch.nn.Sequential(
            torch.nn.Conv2d(128, 64, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(64, 64, 3, padding=1),
            torch.nn.ReLU()
        )

        # Sortie
        self.out_conv = torch.nn.Conv2d(64, 3, 1)


    def forward(self, x):
        # Encoder pass
        enc1_out = self.encoder1(x)
        
        # Bottleneck pass
        bottleneck_out = self.bottleneck(enc1_out)

        # Decoder pass
        up1_out = self.up1_convtransp(bottleneck_out)
        up1_out = torch.cat((up1_out, enc1_out), dim=1)
        up1_out = self.up1_block(up1_out)

        out = self.out_conv(up1_out)
        return out

simple_unet = SimpleUnet()
print(simple_unet)
