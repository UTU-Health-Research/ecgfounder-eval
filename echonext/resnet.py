import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

class SELayer(nn.Module):
    def __init__(self, channel: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, max(1, channel // reduction), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, channel // reduction), channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)


def conv7x1(in_p, out_p, stride=1):
    return nn.Conv1d(in_p, out_p, kernel_size=7, stride=stride, padding=3, bias=False)


def conv1x1(in_p, out_p, stride=1):
    return nn.Conv1d(in_p, out_p, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1      = conv7x1(inplanes, planes, stride)
        self.bn1        = nn.BatchNorm1d(planes)
        self.relu       = nn.ReLU(inplace=True)
        self.dropout    = nn.Dropout(p=0.2)
        self.conv2      = conv7x1(planes, planes)
        self.bn2        = nn.BatchNorm1d(planes)
        self.se         = SELayer(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.se(self.bn2(self.conv2(out)))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)

SIZE_CHANNELS = {
    "large" : [64, 128, 256, 512],
    "medium": [32,  64, 128, 256],
    "small" : [16,  32,  64, 128],
}


class ResNet1D(nn.Module):
    """
    Parameterised SE-ResNet18-style 1-D network.

    Args:
        in_channel : input leads (12)
        n_classes  : output classes
        size       : "large" | "medium" | "small"
    """

    def __init__(self, in_channel: int = 12, n_classes: int = 1,
                 size: str = "large"):
        super().__init__()
        ch = SIZE_CHANNELS[size]          # [c1, c2, c3, c4]
        self.inplanes = ch[0]

        # Stem
        self.conv1   = nn.Conv1d(in_channel, ch[0], kernel_size=15,
                                 stride=2, padding=7, bias=False)
        self.bn1     = nn.BatchNorm1d(ch[0])
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # Residual stages (2 blocks each, mirrors ResNet-18)
        self.layer1 = self._make_layer(BasicBlock, ch[0], blocks=2)
        self.layer2 = self._make_layer(BasicBlock, ch[1], blocks=2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, ch[2], blocks=2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, ch[3], blocks=2, stride=2)

        # Head
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc      = nn.Linear(ch[3] * BasicBlock.expansion, n_classes)

        # Weight init
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm1d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.avgpool(x).view(x.size(0), -1)
        return self.fc(x)

def get_model(n_classes=2, size="large", seed=42, device="cuda"):
    set_seeds(seed)
    model = ResNet1D(in_channel=12, n_classes=n_classes, size=size)
    return model.to(device)
