import os
import torch
import rich.traceback
rich.traceback.install()

from models.unet_ddpm import UnetDDPM
from utils import display_image_grid

def load_ddpm_model(model: torch.nn.Module, path: str) -> tuple[int, torch.Tensor]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model checkpoint not found at {path}")

    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint["model_state"])
    T = checkpoint["T"]
    sigmas_cumprod = checkpoint["sigmas_cumprod"]
    return T, sigmas_cumprod

def sample_ddpm(model: torch.nn.Module, sigmas_cumprod: torch.Tensor, T: int, shape: tuple):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    x = torch.randn(shape, device=device)

    with torch.no_grad():
        for t in reversed(range(1, T + 1)):
            t_tensor = torch.full((shape[0],), t, device=device, dtype=torch.long)

            eps_pred = model(x, t_tensor)

            sigma_t = sigmas_cumprod[t]
            sigma_prev = sigmas_cumprod[t - 1] if t > 1 else torch.tensor(1.0, device=device)

            x0_pred = (x - torch.sqrt(1 - sigma_t) * eps_pred) / torch.sqrt(sigma_t)
            x = torch.sqrt(sigma_prev) * x0_pred + torch.sqrt(1 - sigma_prev) * eps_pred

    return x

if __name__ == "__main__":
    torch.manual_seed(42)

    model = UnetDDPM()
    T, sigmas_cumprod = load_ddpm_model(
        model=model,
        path=os.path.join("models", "unet_ddpm-cifar10-T10-e1.pth"),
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
