import torch

class SimpleUnet(torch.nn.Module):
    """
        A simple U-Net architecture.
        Based on the original U-Net paper:
        https://arxiv.org/abs/1505.04597
    """

    def __init__(self):
        super(SimpleUnet, self).__init__()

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

        # Decoder
        self.up1_convtransp = torch.nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.up1_block = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=128, out_channels=64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            torch.nn.ReLU()
        )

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
