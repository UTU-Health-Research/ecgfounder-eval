"""
SE-ResNet1D baseline trained from scratch in all three experiments.

ResNet-18 layout (2 blocks per stage, channels 64/128/256/512) with 1-D
convolutions, a squeeze-and-excitation layer in every block, and dropout 0.2.
"""
import torch.nn as nn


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


def _conv7(in_p, out_p, stride=1):
    return nn.Conv1d(in_p, out_p, kernel_size=7, stride=stride, padding=3, bias=False)


def _conv1(in_p, out_p, stride=1):
    return nn.Conv1d(in_p, out_p, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = _conv7(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.2)
        self.conv2 = _conv7(planes, planes)
        self.bn2 = nn.BatchNorm1d(planes)
        self.se = SELayer(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.se(self.bn2(self.conv2(out)))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class SEResNet1D(nn.Module):
    CHANNELS = [64, 128, 256, 512]

    def __init__(self, in_channels: int, n_classes: int, kaiming_init: bool = True):
        super().__init__()
        ch = self.CHANNELS
        self.inplanes = ch[0]
        self.conv1 = nn.Conv1d(in_channels, ch[0], kernel_size=15, stride=2,
                               padding=7, bias=False)
        self.bn1 = nn.BatchNorm1d(ch[0])
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(ch[0], blocks=2)
        self.layer2 = self._make_layer(ch[1], blocks=2, stride=2)
        self.layer3 = self._make_layer(ch[2], blocks=2, stride=2)
        self.layer4 = self._make_layer(ch[3], blocks=2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(ch[3], n_classes)

        if kaiming_init:     # otherwise PyTorch's default initialisation
            for m in self.modules():
                if isinstance(m, nn.Conv1d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                elif isinstance(m, nn.BatchNorm1d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(_conv1(self.inplanes, planes, stride),
                                       nn.BatchNorm1d(planes))
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.avgpool(x).view(x.size(0), -1)
        return self.fc(x)
