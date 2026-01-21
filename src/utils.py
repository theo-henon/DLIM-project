import torch
import torchvision
from torchvision import transforms
from torchvision.datasets import VisionDataset, CIFAR10
import matplotlib.pyplot as plt
import numpy as np
import os

def load_datasets(data_dir="./data") -> tuple[VisionDataset, VisionDataset]:
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    ])

    train_dataset = CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    test_dataset = CIFAR10(root=data_dir, train=False, download=True, transform=transform)

    # TODO: Return validation dataset as well
    return train_dataset, test_dataset


def get_data_loader(dataset: VisionDataset, batch_size=8, shuffle=True, num_workers=2) -> torch.utils.data.DataLoader:
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

def display_image_grid(images: torch.Tensor, ncol=8, filename: str = None, figsize=(10,10)):
    """
    Displays a grid of images using matplotlib.
    Args:
        images (torch.Tensor): Tensor of images with shape (B, C, H, W).
        nrow (int): Number of images per row in the grid.
        filename (str, optional): If provided, saves the image grid to this file.
    """

    # Denormalize images from [-1, 1] to [0, 1]
    images = (images + 1) / 2.0
    grid_img = torchvision.utils.make_grid(images, nrow=ncol)
    np_img = grid_img.numpy()
    plt.figure(figsize=figsize)
    plt.imshow(np.transpose(np_img, (1, 2, 0)))
    plt.axis('off')
    
    if filename:
        plt.savefig(filename)
    else:
        plt.show()


def add_gaussian_noise(
    x0: torch.Tensor,
    t: torch.Tensor,
    sigmas_cumprod: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """
    Adds Gaussian noise to the input tensor x0 at timesteps t using the cumulative product of sigmas.
    Args:
        x0 (torch.Tensor): Original input tensor with shape (B, C, H, W).
        t (torch.Tensor): Tensor of timesteps with shape (B,).
        sigmas_cumprod (torch.Tensor): Cumulative product of sigmas for each timestep (T+1,).
        noise (torch.Tensor): Gaussian noise ε ~ N(0, I), same shape as x0.
    Returns:
        torch.Tensor: Noisy tensor x_t.
    """
    sigmas_cumprod = sigmas_cumprod.to(x0.device)

    sigmas = sigmas_cumprod[t].view(-1, 1, 1, 1)

    xt = (
        torch.sqrt(sigmas) * x0 +
        torch.sqrt(1.0 - sigmas) * noise
    )

    return xt

def generate_sigmas_cumprod(T: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> torch.Tensor:
    """
    Generates the cumulative product of sigmas for the diffusion process.
    Args:
        T (int): Total number of timesteps.
        beta_start (float): Starting value of beta.
        beta_end (float): Ending value of beta.
    Returns:
        torch.Tensor: Cumulative product of sigmas with shape (T,).
    """
    # betas for timesteps 1..T
    betas = torch.linspace(beta_start, beta_end, T)
    alphas = 1 - betas
    # cumulative product for timesteps 1..T
    alphas_cumprod = torch.cumprod(alphas, dim=0)

    # Prepend value for t=0 so indexing with t in [0..T] is valid
    sigmas_cumprod = torch.empty(T + 1, dtype=alphas_cumprod.dtype)
    sigmas_cumprod[0] = 1.0
    sigmas_cumprod[1:] = alphas_cumprod
    return sigmas_cumprod
