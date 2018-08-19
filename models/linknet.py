import math
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from .cconv import AddCoordinates
from .drn import drn_d_22

def get_gaussian_kernel(ks):
    t = np.linspace(-10, 10, 30)
    b = np.exp(-ks *(t**2))
    b = b / np.trapz(b)
    k = b[:, np.newaxis] * b[np.newaxis, :]
    return k

class Conv2d(nn.Module):
    def __init__(self, *args):
        super().__init__()
        layer = nn.Conv2d(*args)
        # Init weights
        n = layer.kernel_size[0] * layer.kernel_size[1] * layer.out_channels
        layer.weight.data.normal_(0, math.sqrt(2. / n))
        if not layer.bias is None:
            layer.bias.data.zero_()
        self.layer = layer
    def forward(self, x):
        return self.layer(x)

class ConvTranspose2d(nn.Module):
    def __init__(self, *args):
        super().__init__()
        layer = nn.ConvTranspose2d(*args)
        # Init weights
        n = layer.kernel_size[0] * layer.kernel_size[1] * layer.out_channels
        layer.weight.data.normal_(0, math.sqrt(2. / n))
        if not layer.bias is None:
            layer.bias.data.zero_()
        self.layer = layer
    def forward(self, x):
        return self.layer(x)

class BN2d(nn.Module):
    def __init__(self, *args):
        super().__init__()
        layer = nn.BatchNorm2d(*args)
        layer.weight.data.fill_(1)
        layer.bias.data.zero_()
        self.layer = layer
    def forward(self, x):
        return self.layer(x)

class Lateral(nn.Module):
    def __init__(self, in_channel, out_channel, with_r=True):
        super().__init__()
        r = 3 if with_r else 2
        self.layer = nn.Sequential(
            Conv2d(in_channel + r, out_channel, 1),
            BN2d(out_channel)
        )
        self.coord_adder = AddCoordinates(with_r)
    def forward(self, x):
        x = self.coord_adder(x)
        x = self.layer(x)
        return x

class Conv3x3(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layer = nn.Sequential(
            Conv2d(in_channels, out_channels, 3, 1, 1),
            BN2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.layer(x)

class Linknet(nn.Module):

    def __init__(self, num_classes, base_pretrained=True):
        super().__init__()

        self.num_classes = num_classes

        num_feat = 256
        base = drn_d_22(pretrained=base_pretrained, out_map=True, out_middle=True)
        base.fc = Lateral(base.out_dim, num_feat)
        self.decoder_start = Conv3x3(num_feat, num_feat)

        # remove avgpool and fc
        self.base = base
        up_sample = [False, False, False, True, True]
        base_channels = [512, 256, 128, 64]
        self.residual_idx = [5, 4, 3, 2]

        self.lateral = nn.ModuleList([])
        self.decoder = nn.ModuleList([])
        self.upsample = nn.ModuleList([])

        for in_channels, up in zip(base_channels, up_sample):
            if up:
                self.upsample.append(nn.Sequential(
                    Conv2d(num_feat, num_feat // 4, 1),
                    BN2d(num_feat // 4),
                    nn.ReLU(inplace=True),
                    ConvTranspose2d(num_feat // 4, num_feat // 4, 4, 2, 1),
                    BN2d(num_feat // 4),
                    nn.ReLU(inplace=True),
                    Conv2d(num_feat // 4, num_feat, 1),
                    BN2d(num_feat)
                ))
            else:
                self.upsample.append(nn.Sequential(
                    Conv2d(num_feat, num_feat // 4, 1),
                    BN2d(num_feat // 4),
                    nn.ReLU(inplace=True),
                    Conv2d(num_feat // 4, num_feat // 4, 3, 1, 1),
                    BN2d(num_feat // 4),
                    nn.ReLU(inplace=True),
                    Conv2d(num_feat // 4, num_feat, 1),
                    BN2d(num_feat)
                ))

            self.lateral.append(Lateral(in_channels, num_feat))
            self.decoder.append(nn.Sequential(
                Conv3x3(num_feat, num_feat)
            ))


        self.classifier = nn.Sequential(
            Conv2d(num_feat, num_classes, 1)
        )

        self.smart_add = True

        KERNEL = torch.Tensor(get_gaussian_kernel(0.03))
        KERNEL = KERNEL.unsqueeze(0).unsqueeze(0)
        KERNEL = KERNEL.expand(self.num_classes, 1, -1, -1)

        self.kernel = KERNEL

    def _add(self, x, y):
        if not self.smart_add: return x + y
        if (x.numel() > y.numel()):
            x, y = y, x
        _, _, h, w = y.size()
        x = F.upsample(x, size=(h, w), mode='bilinear', align_corners=True)
        return x + y

    def forward(self, x):

        preds = []

        x, y = self.base(x)
        residuals = [y[i] for i in self.residual_idx]

        # decoder start
        x = self.decoder_start(F.relu(x))

        decoder_path = zip(residuals, self.lateral, self.decoder, self.upsample)
        for r, l, d, u in decoder_path:
            x = u(x)
            x = self._add(F.relu(x), F.relu(l(r)))
            x = d(x)

            _x = self.classifier(x)
            preds.append(_x)

        return preds

    @staticmethod
    def calc_loss(preds, label, kernel):
        label = F.conv2d(label, kernel, groups=kernel.shape[0])

        loss = 0
        loss_factor = 1
        for pred in reversed(preds):
            b, c, h, w = pred.shape
            gt = F.upsample(label.float(), (h, w), mode='bilinear', align_corners=True)
            loss += (loss_factor * F.mse_loss(pred, gt))
            loss_factor = loss_factor * 0.9
        return loss
