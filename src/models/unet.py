import torch
import torch.nn as nn


class TwoConvBlock(nn.Module):
    """Two consecutive convolution blocks with BatchNorm and ReLU."""

    def __init__(self, in_channels, middle_channels, out_channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            middle_channels,
            kernel_size=3,
            padding="same",
        )
        self.bn1 = nn.BatchNorm2d(middle_channels)
        self.rl = nn.ReLU()

        self.conv2 = nn.Conv2d(
            middle_channels,
            out_channels,
            kernel_size=3,
            padding="same",
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.rl(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.rl(x)

        return x


class UpConv(nn.Module):
    """Transposed convolution followed by BatchNorm."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.transconv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.transconv(x)
        x = self.bn(x)

        return x


class UNet(nn.Module):
    """
    U-Net for image segmentation.

    Args:
        num_classes (int):
            Number of output classes.
            Use 2 for LGG and 19 for Cityscapes.
    """

    def __init__(self, num_classes):
        super().__init__()

        if num_classes <= 0:
            raise ValueError("num_classes must be a positive integer.")

        # Encoder
        self.TCB1 = TwoConvBlock(3, 64, 64)
        self.TCB2 = TwoConvBlock(64, 128, 128)
        self.TCB3 = TwoConvBlock(128, 256, 256)
        self.TCB4 = TwoConvBlock(256, 512, 512)
        self.TCB5 = TwoConvBlock(512, 1024, 1024)

        # Decoder
        self.TCB6 = TwoConvBlock(1024, 512, 512)
        self.TCB7 = TwoConvBlock(512, 256, 256)
        self.TCB8 = TwoConvBlock(256, 128, 128)
        self.TCB9 = TwoConvBlock(128, 64, 64)

        # Pooling
        self.avgpool = nn.AvgPool2d(2, stride=2)

        # Up-convolution
        self.UC1 = UpConv(1024, 512)
        self.UC2 = UpConv(512, 256)
        self.UC3 = UpConv(256, 128)
        self.UC4 = UpConv(128, 64)

        # Output layer
        self.conv1 = nn.Conv2d(
            64,
            num_classes,
            kernel_size=1,
        )
        self.soft = nn.Softmax(dim=1)

    def forward(self, x):
        # Encoder
        x = self.TCB1(x)
        x1 = x
        x = self.avgpool(x)

        x = self.TCB2(x)
        x2 = x
        x = self.avgpool(x)

        x = self.TCB3(x)
        x3 = x
        x = self.avgpool(x)

        x = self.TCB4(x)
        x4 = x
        x = self.avgpool(x)

        x = self.TCB5(x)

        # Decoder
        x = self.UC1(x)
        x = torch.cat([x4, x], dim=1)
        x = self.TCB6(x)

        x = self.UC2(x)
        x = torch.cat([x3, x], dim=1)
        x = self.TCB7(x)

        x = self.UC3(x)
        x = torch.cat([x2, x], dim=1)
        x = self.TCB8(x)

        x = self.UC4(x)
        x = torch.cat([x1, x], dim=1)
        x = self.TCB9(x)

        # Output
        x = self.conv1(x)
        x = self.soft(x)

        return x


# Backward compatibility with the original class name.
UNet_2D = UNet
