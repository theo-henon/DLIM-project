import argparse
import rich.traceback
import os
import torch

from train import train_ddpm
from sample import sample_ddpm, load_ddpm_model
from models.unet_ddpm import UnetDDPM
from utils import load_datasets, get_data_loader, generate_sigmas_cumprod, display_image_grid

rich.traceback.install()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A diffusion model application.")
    parser.add_argument("--train", action="store_true", default=False, help="Train the diffusion model.")
    parser.add_argument("--sample", action="store_true", default=True, help="Sample from the diffusion model.")
    args = parser.parse_args()

    if args.train:
        print("Training the diffusion model...")

        train_dataset, test_dataset = load_datasets()
        train_loader = get_data_loader(train_dataset, batch_size=64, shuffle=True, num_workers=16)

        model = UnetDDPM()
        print(model)

        # Hyperparameters for diffusion process
        T=1000
        sigmas_cumprod = generate_sigmas_cumprod(T=T, beta_start=0.0001, beta_end=0.02)
        print(f"sigmas_cumprod shape: {sigmas_cumprod.shape}")
        train_ddpm(model=model, train_loader=train_loader, sigmas_cumprod=sigmas_cumprod, num_epochs=100, T=T)

        if not os.path.exists("models"):
            os.makedirs("models")

        torch.save({
            "model_state": model.state_dict(),
            "sigmas_cumprod": sigmas_cumprod,
            "T": T,
        }, os.path.join("models", "unet_ddpm-cifar10-256-T1000.pth"))
    elif args.sample:
        print("Sampling from the diffusion model...")

        torch.manual_seed(42)

        model = UnetDDPM()
        T, sigmas_cumprod = load_ddpm_model(
            model=model,
            path=os.path.join("models", "unet_ddpm-cifar10-256-T1000.pth"),
        )
        
        print(model)
        print(f"Loaded model from checkpoint with T={T}")
        print(f"sigmas_cumprod shape: {sigmas_cumprod.shape}")

        samples = sample_ddpm(
            model=model,
            sigmas_cumprod=sigmas_cumprod,
            T=T,
            shape=(1024, 3, 32, 32),
        )

        samples = samples.clamp(-1, 1).cpu()
        display_image_grid(samples, ncol=32, filename="samples.png", figsize=(20,20))
