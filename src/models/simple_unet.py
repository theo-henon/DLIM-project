import torch

from abstract_unet import AbstractUnet

class SimpleUnet(AbstractUnet):
    """
        A simple U-Net architecture.
        Based on the original U-Net paper:
        https://arxiv.org/abs/1505.04597
    """

    def __init__(self):
        super(SimpleUnet, self).__init__()

        # Encoder
        self.encoder1, self.pool1 = self._create_encoder_block(in_channels=3, out_channels=64)

        # Bottleneck
        self.bottleneck = self._create_bottleneck(in_channels=64, out_channels=128)

        # Decoder
        self.up1_convtransp, self.up1_block = self._create_decoder_block(in_channels=128, out_channels=64)

        # Sortie
        self.out_conv = torch.nn.Conv2d(in_channels=64, out_channels=3, kernel_size=1)


    def forward(self, x, t=None):
        # Encoder pass
        enc1 = self.encoder1(x)
        enc1_pooled = self.pool1(enc1)

        # Bottleneck pass
        bottleneck_out = self.bottleneck(enc1_pooled)

        # Decoder pass
        up1_out = self.up1_convtransp(bottleneck_out)
        up1_out = torch.cat((up1_out, enc1), dim=1)
        up1_out = self.up1_block(up1_out)

        out = self.out_conv(up1_out)
        return out
