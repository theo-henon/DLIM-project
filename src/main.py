import torch

from torchvision import transforms
from torchvision.datasets import VisionDataset, CIFAR10
import os
import time

from simple_unet import SimpleUnet


def load_datasets(data_dir="./data") -> tuple[VisionDataset, VisionDataset]:
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    ])

    train_dataset = CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    test_dataset = CIFAR10(root=data_dir, train=False, download=True, transform=transform)

    return train_dataset, test_dataset


def get_data_loader(dataset: VisionDataset, batch_size=8, shuffle=True, num_workers=2) -> torch.utils.data.DataLoader:
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def add_gaussian_noise(x0: torch.Tensor, t: torch.Tensor, sigmas_cumprod: torch.Tensor) -> torch.Tensor:
    """
    Adds Gaussian noise to the input tensor x0 at timesteps t using the cumulative product of sigmas.
    Args:
        x0 (torch.Tensor): Original input tensor with shape (B, C, H, W).
        t (torch.Tensor): Tensor of timesteps with shape (B,).
        sigmas_cumprod (torch.Tensor): Cumulative product of sigmas for each timestep (T,).
    Returns:
        torch.Tensor: Noisy tensor at timesteps t.
    """
    noise = torch.randn_like(x0)
    # Ensure sigmas_cumprod is on the same device
    sigmas_cumprod = sigmas_cumprod.to(x0.device)
    # Gather per-sample alpha values and reshape for broadcasting: (B, 1, 1, 1)
    alphas = sigmas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_alphas = torch.sqrt(alphas)
    sqrt_one_minus_alphas = torch.sqrt(1.0 - alphas)
    xt = sqrt_alphas * x0 + sqrt_one_minus_alphas * noise
    return xt


def train_ddpm(
    model: SimpleUnet,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    sigmas_cumprod: torch.Tensor,
    T: int,
    num_epochs: int = 1,
    log_every: int = 100
):
    model.to(device)
    model.train()

    global_step = 0

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        start_time = time.time()

        for step, (x0, _) in enumerate(dataloader):
            x0 = x0.to(device)

            # 1. sample t ~ Uniform(0, T)
            t = torch.randint(0, T, (x0.size(0),), device=device)

            # 2. sample noise
            noise = torch.randn_like(x0)

            # 3. compute x_t
            xt = add_gaussian_noise(x0, t, sigmas_cumprod)

            # 4. predict noise
            noise_pred = model(xt)

            # 5. loss
            loss = torch.nn.functional.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # logging
            epoch_loss += loss.item()
            global_step += 1

            if step % log_every == 0:
                print(
                    f"[Epoch {epoch+1}/{num_epochs}] "
                    f"[Step {step}/{len(dataloader)}] "
                    f"Loss: {loss.item():.6f}"
                )

        epoch_time = time.time() - start_time
        avg_epoch_loss = epoch_loss / len(dataloader)

        print(
            f"=== Epoch {epoch+1} completed === "
            f"Avg Loss: {avg_epoch_loss:.6f} | "
            f"Time: {epoch_time:.2f}s"
        )



# Load CIFAR-10 dataset
train_dataset, test_dataset = load_datasets()
print(f"Number of training samples: {len(train_dataset)}")
print(f"Number of test samples: {len(test_dataset)}")

batch_size = 8
num_workers = 2
train_loader = get_data_loader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
test_loader = get_data_loader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# Example of iterating through the datasets
for batch_images, _ in train_loader:
    print(f"Train batch of images shape: {batch_images.shape}")
    break  # Just to demonstrate, we break after the first batch

for batch_images, _ in test_loader:
    print(f"Test batch of images shape: {batch_images.shape}")
    break  # Just to demonstrate, we break after the first batch

simple_unet = SimpleUnet()
print(simple_unet)

# Hyperparameters for diffusion process
T = 1000  # Total timesteps
beta_start, beta_end = 0.0001, 0.02
betas = torch.linspace(beta_start, beta_end, T)
sigmas = 1 - betas
sigmas_cumprod = torch.cumprod(sigmas, dim=0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
optim = torch.optim.Adam(simple_unet.parameters(), lr=1e-4)
train_ddpm(simple_unet, train_loader, optim, device, sigmas_cumprod, T)
