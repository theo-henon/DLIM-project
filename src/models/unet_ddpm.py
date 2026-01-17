import torch
import math
import torch.nn.functional as F

def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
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
        self.enc_block1, self.pool1 = self._create_encoder_block(in_channels=3, out_channels=64)
        self.enc_block2, self.pool2 = self._create_encoder_block(in_channels=64, out_channels=128)

        # Bottleneck + time embedding
        self.bottleneck = self._create_bottleneck(in_channels=128, out_channels=256)
        self.time_dim = time_dim
        self.time_mlp = self._create_time_mlp(time_dim=time_dim)

        # Decoder
        self.dec_convtransp1, self.dec_block1 = self._create_decoder_block(in_channels=256, out_channels=128)
        self.dec_convtransp2, self.dec_block2 = self._create_decoder_block(in_channels=128, out_channels=64)

        # Output
        self.out_conv = torch.nn.Conv2d(in_channels=64, out_channels=3, kernel_size=1)


    def _create_encoder_block(self, in_channels: int, out_channels: int) -> tuple[torch.nn.Sequential, torch.nn.MaxPool2d]:
        conv_block = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, padding=1),
            torch.nn.ReLU(),
        )
        pool = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        return conv_block, pool
        
    def _create_bottleneck(self, in_channels: int, out_channels: int) -> torch.nn.Sequential:
        bottleneck = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, padding=1),
            torch.nn.ReLU(),
        )
        return bottleneck
    
    def _create_time_mlp(self, time_dim: int) -> torch.nn.Sequential:
        time_mlp = torch.nn.Sequential(
            torch.nn.Linear(in_features=time_dim, out_features=time_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(in_features=time_dim, out_features=time_dim),
        )
        return time_mlp
    
    def _create_decoder_block(self, in_channels: int, out_channels: int) -> tuple[torch.nn.ConvTranspose2d, torch.nn.Sequential]:
        conv_transpose = torch.nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels, kernel_size=2, stride=2)
        conv_block = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, padding=1),
            torch.nn.ReLU(),
        )
        return conv_transpose, conv_block

    def forward(self, x, t):
        # Encoder pass
        x = self.enc_block1(x)
        enc1 = x # Save for skip connection
        x = self.pool1(x)
        x = self.enc_block2(x)
        enc2 = x # Save for skip connection
        x = self.pool2(x)

        # Bottleneck pass + embedding
        t_emb = sinusoidal_embedding(t, self.time_dim)
        t_emb = self.time_mlp(t_emb)[:, :, None, None]
        x = self.bottleneck(x) + t_emb

        # Decoder pass
        x = self.dec_convtransp1(x)
        skip1 = torch.cat((x, enc2), dim=1) # Skip connection
        x = self.dec_block1(skip1)
        x = self.dec_convtransp2(x)
        skip2 = torch.cat((x, enc1), dim=1) # Skip connection
        x = self.dec_block2(skip2)
        out = self.out_conv(x)

        return out
