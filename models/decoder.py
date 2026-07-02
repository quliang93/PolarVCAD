import torch
import numpy as np
from torch import nn
from efficientnet_pytorch import EfficientNet
from dropblock import DropBlock2D
import torch.nn.functional as F


class DoubleConvCircular(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, mid_channels: int = None):
        super(DoubleConvCircular, self).__init__()

        mid_channels = out_channels if mid_channels is None else mid_channels
        '''
        padding=(1, 0) makes padding zero along the distance axis
        Padding in circular mode along the angle axis will be implemented in forward
        '''
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=(3, 3), padding=(1, 0)),
            nn.BatchNorm2d(mid_channels),
            nn.LeakyReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channels, out_channels, kernel_size=(3, 3), padding=(1, 0)),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True)
        )

    def forward(self, x):
        x = F.pad(x, (1, 1, 0, 0), mode='circular')
        x = self.conv1(x)
        x = F.pad(x, (1, 1, 0, 0), mode='circular')
        x = self.conv2(x)
        return x


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()

        self.max_pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConvCircular(in_channels, out_channels)
        )

    def forward(self, x):
        return self.max_pool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_dropblock: bool = False):
        super(Up, self).__init__()

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = DoubleConvCircular(in_channels, out_channels)

        self.dropblock = None
        if use_dropblock:
            self.dropblock = DropBlock2D(block_size=7, drop_prob=0.5)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, (diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2))

        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        if self.dropblock is not None:
            x = self.dropblock(x)
        return x



class CADUnet(nn.Module):
    def __init__(self, in_channel: int, use_dropblock: bool = False):
        super(CADUnet, self).__init__()
        self.inc = DoubleConvCircular(in_channel, 64)

        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 512)

        self.up1 = Up(512 * 2, 256, use_dropblock)
        self.up2 = Up(256 * 2, 128, use_dropblock)
        self.up3 = Up(128 * 2, 64, use_dropblock)
        self.up4 = Up(64 * 2, 64, use_dropblock)

        self.outc = DoubleConvCircular(64, 1, 32)

    def forward(self, x0):  # [1, 64, 128, 384]
        x1 = self.inc(x0)  # [1, 64, 128, 384]
        # print('x1 shape:', x1.shape)

        x2 = self.down1(x1)  # [1, 128, 64, 192]
        # print('x2 shape:', x2.shape)
        x3 = self.down2(x2)  # [1, 256, 32, 96]
        # print('x3 shape:', x3.shape)
        x4 = self.down3(x3)  # [1, 512, 16, 48]
        # print('x4 shape:', x4.shape)
        x5 = self.down4(x4)  # [1, 512, 8, 24]
        # print('x5 shape:', x5.shape)

        x = self.up1(x5, x4)  # [1, 256, 16, 48]
        # print('up1 shape:', x.shape)
        x = self.up2(x, x3)  # [1, 128, 32, 96]
        # print('up2 shape:', x.shape)
        x = self.up3(x, x2)  # [1, 64, 64, 192]
        # print('up3 shape:', x.shape)
        x = self.up4(x, x1)  # [1, 64, 128, 384]
        # print('up4 shape:', x.shape)

        out = self.outc(x)
        # print('out shape:', out.shape)
        return torch.squeeze(out, 1)
