"""Plain 2D U-Net (B0). Same design as the BraTS B0 baseline: conv-IN-LeakyReLU blocks, strided-conv downsampling."""
import torch
import torch.nn as nn


def _block(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.InstanceNorm2d(cout, affine=True), nn.LeakyReLU(0.01, True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.InstanceNorm2d(cout, affine=True), nn.LeakyReLU(0.01, True))


class UNet2D(nn.Module):
    def __init__(self, in_ch=1, n_classes=4, base=32, levels=6, max_ch=320, extra_out=0):
        super().__init__()
        chs = [min(base * 2 ** i, max_ch) for i in range(levels)]
        self.enc = nn.ModuleList([_block(in_ch, chs[0])] + [_block(chs[i - 1], chs[i], 2) for i in range(1, levels)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(chs[i], chs[i - 1], 2, 2) for i in range(levels - 1, 0, -1)])
        self.dec = nn.ModuleList([_block(2 * chs[i - 1], chs[i - 1]) for i in range(levels - 1, 0, -1)])
        self.head = nn.Conv2d(chs[0], n_classes, 1)
        # extra_out > 0 adds regression outputs (B2: distance map + centre heatmap); B0 uses 0
        self.extra = nn.Conv2d(chs[0], extra_out, 1) if extra_out else None
        self.divisor = 2 ** (levels - 1)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x); skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        logits = self.head(x)
        return (logits, self.extra(x)) if self.extra is not None else logits
