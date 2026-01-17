import torch

from utils import add_gaussian_noise
import time

def train_ddpm(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    num_epochs: int,
    sigmas_cumprod: torch.Tensor,
    T: int,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    model.to(device)
    model.train()

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        start_time = time.time()

        for step, (x0, _) in enumerate(train_loader):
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

            if step % 100 == 0:
                print(
                    f"[Epoch {epoch+1}/{num_epochs}] "
                    f"[Step {step}/{len(train_loader)}] "
                    f"Loss: {loss.item():.6f}"
                )

        epoch_time = time.time() - start_time

        print(
            f"=== Epoch {epoch+1} completed === "
            f"Loss: {loss.item():.6f} | "
            f"Time: {epoch_time:.2f}s"
        )
