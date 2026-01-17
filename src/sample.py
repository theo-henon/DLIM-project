import torch

def sample_ddpm(model: torch.nn.Module, sigmas_cumprod: torch.Tensor, T: int, shape: tuple):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()

    x = torch.randn(shape, device=device)

    with torch.no_grad():
        for t in reversed(range(1, T + 1)):
            t_tensor = torch.full((shape[0],), t, device=device, dtype=torch.long)

            # TODO: Modify model to also take t as input
            eps_pred = model(x)

            sigma_t = sigmas_cumprod[t]
            sigma_prev = sigmas_cumprod[t - 1] if t > 1 else torch.tensor(1.0, device=device)

            x0_pred = (x - torch.sqrt(1 - sigma_t) * eps_pred) / torch.sqrt(sigma_t)
            x = torch.sqrt(sigma_prev) * x0_pred + torch.sqrt(1 - sigma_prev) * eps_pred

    return x
