import torch
import math
import torch.nn.functional as F

def sinusoidal_embedding(timesteps, dim):
    """
    timesteps: (B,)
    returns: (B, dim)
    """
    device = timesteps.device
    half_dim = dim // 2

    emb = torch.exp(
        -math.log(10000) * torch.arange(half_dim, device=device) / (half_dim - 1)
    )

    emb = timesteps[:, None].float() * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)

    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))

    return emb

class UnetDDPM(torch.nn.Module):
    """
        A simple U-Net architecture.
        Based on the original U-Net paper:
        https://arxiv.org/abs/1505.04597

        Add a sinusoidal positional encoding for timestep t as additional input to the model.
        Based on "Attention Is All You Need" paper:
        https://arxiv.org/pdf/1706.03762
    """

    def __init__(self, time_dim: int = 128):
        super(UnetDDPM, self).__init__()

        # Encoder
        self.encoder1 = torch.nn.Sequential(
            # Conv block 1
            torch.nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
        )

        # Pooling separated so we can keep pre-pooled features for skip connections
        self.pool1 = torch.nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            torch.nn.ReLU(),
        )

        # Time embedding MLP
        self.time_dim = time_dim
        self.time_mlp = torch.nn.Sequential(
            torch.nn.Linear(in_features=time_dim, out_features=time_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(in_features=time_dim, out_features=time_dim),
        )

        # Decoder
        self.up1_convtransp = torch.nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=2, stride=2)
        self.up1_block = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=128, out_channels=64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            torch.nn.ReLU()
        )

        # Sortie
        self.out_conv = torch.nn.Conv2d(in_channels=64, out_channels=3, kernel_size=1)


    def forward(self, x, t):
        # Encoder pass
        enc1 = self.encoder1(x)
        enc1_pooled = self.pool1(enc1)

        # Embedding for time step
        t_emb = sinusoidal_embedding(t, self.time_dim)
        t_emb = self.time_mlp(t_emb)[:, :, None, None]

        # Bottleneck pass + embedding
        bottleneck_out = self.bottleneck(enc1_pooled)
        bottleneck_out = bottleneck_out + t_emb

        # Decoder pass
        up1_out = self.up1_convtransp(bottleneck_out)
        up1_out = torch.cat((up1_out, enc1), dim=1)
        up1_out = self.up1_block(up1_out)

        out = self.out_conv(up1_out)
        return out
