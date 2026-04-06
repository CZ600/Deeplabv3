import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(
                in_ch // 2, in_ch // 2, kernel_size=2, stride=2
            )
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(
            x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2]
        )
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    UNet with ResNet50 backbone encoder.

    Encoder: ResNet50 (stem + layer1-4)
        - stem:     64ch,  H/4
        - layer1:  256ch,  H/4
        - layer2:  512ch,  H/8
        - layer3: 1024ch, H/16
        - layer4: 2048ch, H/32

    Decoder: 3 Up blocks (H/32 → H/16 → H/8 → H/4) + 4x final upsample to H
    """

    def __init__(self, num_classes=2, base_c=64, bilinear=True, pretrained=True):
        super().__init__()
        self.num_classes = num_classes
        self.base_c = base_c
        self.bilinear = bilinear

        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = resnet50(weights=weights)

        self.encoder_stem = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool
        )
        self.encoder1 = resnet.layer1  # 256ch,  H/4
        self.encoder2 = resnet.layer2  # 512ch,  H/8
        self.encoder3 = resnet.layer3  # 1024ch, H/16
        self.encoder4 = resnet.layer4  # 2048ch, H/32

        factor = 2 if bilinear else 1
        bn_ch = base_c * 16 // factor
        s3_ch = base_c * 8 // factor
        s2_ch = base_c * 4 // factor
        s1_ch = base_c * 2 // factor

        self.bottleneck = DoubleConv(2048, bn_ch)

        self.skip3_proj = nn.Sequential(
            nn.Conv2d(1024, s3_ch, 1, bias=False),
            nn.BatchNorm2d(s3_ch),
            nn.ReLU(inplace=True),
        )
        self.skip2_proj = nn.Sequential(
            nn.Conv2d(512, s2_ch, 1, bias=False),
            nn.BatchNorm2d(s2_ch),
            nn.ReLU(inplace=True),
        )
        self.skip1_proj = nn.Sequential(
            nn.Conv2d(256, s1_ch, 1, bias=False),
            nn.BatchNorm2d(s1_ch),
            nn.ReLU(inplace=True),
        )

        self.up1 = Up(bn_ch + s3_ch, s3_ch, bilinear)
        self.up2 = Up(s3_ch + s2_ch, s2_ch, bilinear)
        self.up3 = Up(s2_ch + s1_ch, s1_ch, bilinear)

        self.up_final = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=True)
        self.out_conv = OutConv(s1_ch, num_classes)

    def forward(self, x):
        x0 = self.encoder_stem(x)
        x1 = self.encoder1(x0)
        x2 = self.encoder2(x1)
        x3 = self.encoder3(x2)
        x4 = self.encoder4(x3)

        bn = self.bottleneck(x4)

        d1 = self.up1(bn, self.skip3_proj(x3))
        d2 = self.up2(d1, self.skip2_proj(x2))
        d3 = self.up3(d2, self.skip1_proj(x1))

        out = self.up_final(d3)
        out = self.out_conv(out)
        return out
