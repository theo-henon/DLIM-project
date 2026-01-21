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
    training_grp = parser.add_argument_group("Training Mode")
    training_grp.add_argument("--train", action="store_true", default=False, help="Enter training mode for the diffusion model.")
    training_grp.add_argument("--batch-size", type=int, default=64, help="Batch size for model input.")
    training_grp.add_argument("--num-workers", type=int, default=16, help="Number of workers for data loading.")
    training_grp.add_argument("--no-shuffle", action="store_true", default=False, help="If enabled, do not shuffle the dataset during training.")
    training_grp.add_argument("--num-epochs", type=int, default=100, help="Number of epochs for training.")
    training_grp.add_argument("--checkpoints", type=int, help="Number of epochs between saving model checkpoints. If not set, no intermediate checkpoints are saved.")
    training_grp.add_argument("--checkpoints-path", type=str, default="models", help="Path to save model checkpoints.")
    training_grp.add_argument("--diffusion-steps", type=int, default=1000, help="Number of diffusion steps.")
    training_grp.add_argument("--beta-start", type=float, default=0.0001, help="Starting value of beta for diffusion process.")
    training_grp.add_argument("--beta-end", type=float, default=0.02, help="Ending value of beta for diffusion process.")
    
    # Sampling args
    sampling_grp = parser.add_argument_group("Sampling Mode")
    sampling_grp.add_argument("--sample", action="store_true", default=True, help="Enter sampling mode to generate samples from a trained model.")
    sampling_grp.add_argument("--n-samples", type=int, default=1, help="Number of samples to generate.")
    sampling_grp.add_argument("--sample-size",type=int, nargs=2, default=(32, 32), metavar=("WIDTH", "HEIGHT"), help="Width and height of generated samples (WIDTH HEIGHT).",)
    sampling_grp.add_argument("--sample-output", type=str, default="samples.png", help="Output file for generated samples.")
    sampling_grp.add_argument("--model-path", type=str, help="Path to the trained model checkpoint.")
    sampling_grp.add_argument("--seed", type=int, help="Random seed for sampling.")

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

        model = UnetDDPM()
        
        T, sigmas_cumprod = load_ddpm_model(
            model=model,
            path=args.model_path,
        )
        
        print(f"Loaded model from {args.model_path}")
        print(f"Diffusion steps (T): {T}")
        print(f"Sigmas shape: {sigmas_cumprod.shape}")

        n_samples, sample_size, sample_output = args.n_samples, args.sample_size, args.sample_output
        if args.seed is not None:
            torch.manual_seed(args.seed)

        samples = sample_ddpm(
            model=model,
            sigmas_cumprod=sigmas_cumprod,
            T=T,
            shape=(n_samples, 3, sample_size[0], sample_size[1]),
        )
        samples = samples.clamp(-1, 1).cpu()
        print(f"Generated {n_samples} samples of size {sample_size[0]}x{sample_size[1]}")

        # Display a squared grid of the samples
        ncol = int(n_samples**0.5)
        figsize = ((ncol * sample_size[0] + 200) // 100, (ncol * sample_size[1] + 200) // 100)
        display_image_grid(samples, ncol=ncol, filename=sample_output, figsize=figsize)
        print(f"Saved samples to {sample_output} of size {figsize[0]*100}x{figsize[1]*100} pixels")
