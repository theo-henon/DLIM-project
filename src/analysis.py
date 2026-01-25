import numpy as np
import torch
import matplotlib.pyplot as plt
from torchinfo import summary
import os

from rich.traceback import install
install()

from utils import load_datasets, get_data_loader, generate_sigmas_cumprod, add_gaussian_noise
from models.unet_ddpm import UnetDDPM
from train import train_ddpm

def plot_noisy_images(dataset, T=1000, steps_to_show=[0, 100, 200, 300, 1000]):
    """
    Generates and plots noisy images at specified timesteps.

    Args:
        T (int): Total number of timesteps.
        steps_to_show (list): List of timesteps to display in the final plot.
    """    
    # Select one image from the training set
    x0, _ = dataset[0]
    x0 = x0.unsqueeze(0)  # add batch dim -> shape (1, C, H, W)

    sigmas_cumprod = generate_sigmas_cumprod(T=T, beta_start=0.0001, beta_end=0.02)
    noisy_images = []

    # Generate noisy images for each timestep
    for t in range(0, T + 1):
        t_tensor = torch.tensor([t], dtype=torch.long, device=x0.device)
        noise = torch.randn_like(x0)
        noisy_image = add_gaussian_noise(x0=x0, t=t_tensor, sigmas_cumprod=sigmas_cumprod, noise=noise)
        noisy_images.append(noisy_image)

    # Create a combined plot showing selected steps with timestep values 'behind' images
    steps_to_show = [min(max(0, s), T) for s in steps_to_show]  # clamp steps to valid range

    fig, axes = plt.subplots(1, len(steps_to_show), figsize=(15, 4))
    for ax, step in zip(axes, steps_to_show):
        img_t = noisy_images[step].squeeze(0).permute(1, 2, 0).cpu().numpy()
        img_t = (img_t + 1.0) / 2.0
        img_t = np.clip(img_t, 0.0, 1.0)

        # show image fully
        ax.imshow(img_t, vmin=0.0, vmax=1.0, zorder=1, alpha=1.0)

        # hide ticks and spines but keep axis available for the xlabel
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        # place timestep label below the image and ensure it's visible
        ax.set_xlabel(f"t={step}", fontsize=14, labelpad=10)
        ax.xaxis.set_visible(True)

    # ensure space for xlabels under subplots
    plt.subplots_adjust(bottom=0.18)

    plt.tight_layout()
    fig.savefig("noisy_steps_grid.png")
    plt.close(fig)

def plot_model_loss(history: dict):
    """
    Plots the training loss curve from the history dictionary.

    Args:
        history (dict): Dictionary containing training history with 'loss' key.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(history['loss'], label='Training Loss')
    plt.xlabel('Epoch')
    # force x axis to be integer
    plt.xticks(range(0, len(history['loss']), max(1, len(history['loss']) // 10)))
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.yscale('log')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("training_loss_curve.png")
    plt.close()

def print_model_summary(model: torch.nn.Module, input_size: tuple):
    class Wrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x, t):
            return self.model(x, t)
    wrapper_model = Wrapper(model)
    summary(wrapper_model, input_size=input_size)

if __name__ == "__main__":
    # Load datasets & data loaders
    print("Loading datasets...")
    train_dataset, _ = load_datasets()
    train_loader = get_data_loader(train_dataset, batch_size=128, num_workers=16, shuffle=True)

    # Plot noisy images at specified timesteps
    print("Generating and plotting noisy images at specified timesteps...")
    plot_noisy_images(train_dataset, T=1000, steps_to_show=[0, 100, 200, 300, 1000])

    # Print model summary
    print("Printing model summary...")
    unet_ddpm = UnetDDPM()
    # x de shape (batch, channels, H, W), t de shape (batch,)
    print_model_summary(unet_ddpm, input_size=((1, 3, 32, 32), (1,)))

    # Plot training loss curve
    print("Training model and plotting loss curve...")
    T = 1000
    sigmas_cumprod = generate_sigmas_cumprod(T=T, beta_start=0.0001, beta_end=0.02)
    analysis_models_dir = "models/analysis"
    os.makedirs(analysis_models_dir, exist_ok=True)
    history = train_ddpm(
        model=unet_ddpm,
        train_loader=train_loader,
        num_epochs=100,
        sigmas_cumprod=sigmas_cumprod,
        T=T,
        output_path=analysis_models_dir,
        checkpoints=10,
    )
    # Build CSV history using csv module
    history_path = os.path.join(analysis_models_dir, "training_history.csv")
    import csv
    with open(history_path, mode='w', newline='') as csv_file:
        fieldnames = ['epoch', 'loss']
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for i, loss in enumerate(history['loss']):
            writer.writerow({'epoch': i+1, 'loss': loss})

    # Save plot of training loss
    plot_model_loss(history)
