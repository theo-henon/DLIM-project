import torch

from models.unet_ddpm import UnetDDPM
from utils import add_gaussian_noise, generate_sigmas_cumprod, get_data_loader, load_datasets
import time
import os
import rich.traceback
rich.traceback.install()

def save_model(
    model: torch.nn.Module,
    sigmas_cumprod: torch.Tensor,
    T: int,
    epoch: int,
    output_path: str = "models",
):
    model_path = os.path.join(output_path, f"unet_ddpm-cifar10-T{T}-e{epoch}.pth")
    torch.save({
        "model_state": model.state_dict(),
        "sigmas_cumprod": sigmas_cumprod,
        "T": T,
        "epoch": epoch,
    }, model_path)
    print(f"Checkpoint saved to {model_path}")

def train_ddpm(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    num_epochs: int,
    sigmas_cumprod: torch.Tensor,
    T: int,
    output_path: str = "models",
    checkpoints: int | None = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    model.to(device)
    model.train()

    history = {"loss": []}
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        start_time = time.time()

        for step, (x0, _) in enumerate(train_loader):
            x0 = x0.to(device)
            B = x0.size(0)

            # 1. sample t ~ Uniform({1, ..., T})
            t = torch.randint(1, T + 1, (B,), device=device)

            # 2. sample epsilon ~ N(0, I)
            noise = torch.randn_like(x0)

            # 3. compute x_t using THE SAME noise
            xt = add_gaussian_noise(
                x0=x0,
                t=t,
                sigmas_cumprod=sigmas_cumprod,
                noise=noise,
            )

            # 4. predict noise ε_theta(x_t, t)
            noise_pred = model(xt, t)

            # 5. loss = ||ε - ε_theta||^2
            loss = torch.nn.functional.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            if step % 100 == 0:
                print(f"[Epoch {epoch+1}/{num_epochs}] [Step {step}/{len(train_loader)}] Loss: {loss.item():.6f}", end="\r")

        history["loss"].append(loss.item())
        epoch_time = time.time() - start_time
        print(
            f"=== Epoch {epoch+1} completed === "
            f"Loss: {epoch_loss / len(train_loader):.6f} | "
            f"Time: {epoch_time:.2f}s"
        )

        if checkpoints is not None and (epoch + 1) % checkpoints == 0:
            save_model(model, sigmas_cumprod=sigmas_cumprod, T=T, epoch=epoch+1, output_path=output_path)

    save_model(model, sigmas_cumprod=sigmas_cumprod, T=T, epoch=num_epochs, output_path=output_path)
    return history
