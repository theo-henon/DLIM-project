import torch
import math
import torch.nn.functional as F

from models.abstract_unet import AbstractUnet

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

class UnetDDPM(AbstractUnet):
    """
        A simple U-Net architecture.
        Based on the original U-Net paper:
        https://arxiv.org/abs/1505.04597

        Add a sinusoidal positional encoding for timestep t as additional input to the model.
        Based on "Attention Is All You Need" paper:
        https://arxiv.org/pdf/1706.03762
    """

    def __init__(self):
        super(UnetDDPM, self).__init__()

        # Encoder
        self.enc_block1, self.pool1 = self._create_encoder_block(in_channels=3, out_channels=64)
        self.time_dim_enc1 = self.enc_block1[0].out_channels
        self.time_mlp_enc1 = self._create_time_mlp(time_dim=self.time_dim_enc1)
        self.enc_block2, self.pool2 = self._create_encoder_block(in_channels=64, out_channels=128)
        self.time_dim_enc2 = self.enc_block2[0].out_channels
        self.time_mlp_enc2 = self._create_time_mlp(time_dim=self.time_dim_enc2)

        # Bottleneck + time embedding
        self.bottleneck = self._create_bottleneck(in_channels=128, out_channels=256)
        self.time_dim_bottleneck = self.bottleneck[0].out_channels 
        self.time_mlp_bottleneck = self._create_time_mlp(time_dim=self.time_dim_bottleneck)

        # Decoder
        self.dec_convtransp1, self.dec_block1 = self._create_decoder_block(in_channels=256, out_channels=128)
        self.time_dim_dec1 = self.dec_block1[0].out_channels
        self.time_mlp_dec1 = self._create_time_mlp(time_dim=self.time_dim_dec1)
        self.dec_convtransp2, self.dec_block2 = self._create_decoder_block(in_channels=128, out_channels=64)
        self.time_dim_dec2 = self.dec_block2[0].out_channels
        self.time_mlp_dec2 = self._create_time_mlp(time_dim=self.time_dim_dec2)

        # Output
        self.out_conv = torch.nn.Conv2d(in_channels=64, out_channels=3, kernel_size=1)

    
    def _create_time_mlp(self, time_dim: int) -> torch.nn.Sequential:
        time_mlp = torch.nn.Sequential(
            torch.nn.Linear(in_features=time_dim, out_features=time_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(in_features=time_dim, out_features=time_dim),
        )
        return time_mlp

    def forward(self, x, t):
        # Encoder pass
        x = self.enc_block1(x)
        t_emb = sinusoidal_embedding(t, self.time_dim_enc1)
        t_emb = self.time_mlp_enc1(t_emb)[:, :, None, None]
        x = x + t_emb
        enc1 = x # Save for skip connection
        x = self.pool1(x)
        x = self.enc_block2(x)
        t_emb = sinusoidal_embedding(t, self.time_dim_enc2)
        t_emb = self.time_mlp_enc2(t_emb)[:, :, None, None]
        x = x + t_emb
        enc2 = x # Save for skip connection
        x = self.pool2(x)

        # Bottleneck pass + embedding
        t_emb = sinusoidal_embedding(t, self.time_dim_bottleneck)
        t_emb = self.time_mlp_bottleneck(t_emb)[:, :, None, None]
        x = self.bottleneck(x) + t_emb

        # Decoder pass
        x = self.dec_convtransp1(x)
        skip1 = torch.cat((x, enc2), dim=1) # Skip connection
        x = self.dec_block1(skip1)
        t_emb = sinusoidal_embedding(t, self.time_dim_dec1)
        t_emb = self.time_mlp_dec1(t_emb)[:, :, None, None]
        x = x + t_emb
        x = self.dec_convtransp2(x)
        skip2 = torch.cat((x, enc1), dim=1) # Skip connection
        x = self.dec_block2(skip2)
        t_emb = sinusoidal_embedding(t, self.time_dim_dec2)
        t_emb = self.time_mlp_dec2(t_emb)[:, :, None, None]
        x = x + t_emb
        out = self.out_conv(x)

        return out
