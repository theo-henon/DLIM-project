import torch
from abc import ABC, abstractmethod

class AbstractUnet(torch.nn.Module, ABC):
    """
    Abstract U-Net model class for diffusion.
    This class should be inherited by specific U-Net implementations.
    """

    def __init__(self):
        super(AbstractUnet, self).__init__()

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

    def _create_decoder_block(self, in_channels: int, out_channels: int) -> tuple[torch.nn.ConvTranspose2d, torch.nn.Sequential]:
        conv_transpose = torch.nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels, kernel_size=2, stride=2)
        conv_block = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, padding=1),
            torch.nn.ReLU(),
        )
        return conv_transpose, conv_block
    
    @abstractmethod
    def forward(self, x, t):
        raise NotImplementedError("Forward method must be implemented by subclasses.")
