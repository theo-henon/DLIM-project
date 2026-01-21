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

    # Training args
    parser.add_argument("--train", action="store_true", default=False, help="Train the diffusion model.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for training.")
    parser.add_argument("--num-workers", type=int, default=16, help="Number of workers for data loading.")
    parser.add_argument("--no-shuffle", action="store_true", default=False, help="If enabled, do not shuffle the dataset during training.")
    parser.add_argument("--num-epochs", type=int, default=100, help="Number of epochs for training.")
    parser.add_argument("--checkpoints", type=int, default=10, help="Number of epochs between saving model checkpoints.")
    parser.add_argument("--checkpoints-path", type=str, default="models", help="Path to save model checkpoints.")
    parser.add_argument("--diffusion-steps", type=int, default=1000, help="Number of diffusion steps.")
    parser.add_argument("--beta-start", type=float, default=0.0001, help="Starting value of beta for diffusion process.")
    parser.add_argument("--beta-end", type=float, default=0.02, help="Ending value of beta for diffusion process.")
    
    # Sampling args
    parser.add_argument("--sample", action="store_true", default=True, help="Sample from the diffusion model.")
    args = parser.parse_args()

    if args.train:
        print("Training the diffusion model...")

        train_dataset, test_dataset = load_datasets()
        train_loader = get_data_loader(train_dataset, batch_size=args.batch_size, shuffle=not args.no_shuffle, num_workers=args.num_workers)

        model = UnetDDPM()

        # Hyperparameters for diffusion process
        T=args.diffusion_steps
        sigmas_cumprod = generate_sigmas_cumprod(T=T, beta_start=args.beta_start, beta_end=args.beta_end)
        
        if not os.path.exists(args.checkpoints_path):
            os.makedirs(args.checkpoints_path)

        train_ddpm(
            model=model, 
            train_loader=train_loader, 
            sigmas_cumprod=sigmas_cumprod, 
            num_epochs=args.num_epochs, 
            T=T, 
            output_path=args.checkpoints_path,
            checkpoints=args.checkpoints
        )
        
        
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
