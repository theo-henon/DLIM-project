from models.simple_unet import SimpleUnet
from models.unet_ddpm import UnetDDPM
from utils import load_datasets, display_image_grid, get_data_loader, generate_sigmas_cumprod
from train import train_ddpm
from sample import sample_ddpm

# Load CIFAR-10 dataset
train_dataset, test_dataset = load_datasets()
print(f"Number of training samples: {len(train_dataset)}")
print(f"Number of test samples: {len(test_dataset)}")

batch_size = 8
num_workers = 2
train_loader = get_data_loader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
test_loader = get_data_loader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# Display images of the next batch images from both datasets as a grid and save to file
train_batch_images = next(iter(train_loader))[0]
test_batch_images = next(iter(test_loader))[0]
display_image_grid(train_batch_images, ncol=batch_size // 2, filename="train_images_grid.png")
display_image_grid(test_batch_images, ncol=batch_size // 2, filename="test_images_grid.png")

model = UnetDDPM(time_dim=128)
print(model)

# Hyperparameters for diffusion process
T=1000
sigmas_cumprod = generate_sigmas_cumprod(T=T, beta_start=0.0001, beta_end=0.02)
train_ddpm(model=model, train_loader=train_loader, sigmas_cumprod=sigmas_cumprod, num_epochs=10, T=T)

samples = sample_ddpm(
    model=model,
    sigmas_cumprod=sigmas_cumprod,
    T=T,
    shape=(16, 3, 32, 32),
)

samples = samples.clamp(-1, 1).cpu()
display_image_grid(samples, ncol=4, filename="samples.png")
