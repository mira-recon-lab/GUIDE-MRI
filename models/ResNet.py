# --------------------------------------------------------------
# ResNet.py
# ResNet : Weight-shared residual CNN denoiser R(x; theta, alpha, beta)
#          Conv -> [Modulator -> Conv -> ReLU -> Conv] x L -> Conv (+ global skip) -> Conv
# --------------------------------------------------------------

import torch.nn as nn

from .modules import ModulatedResBlocksModule


class ResNet(nn.Module):
    def __init__(self, in_ch=2, out_ch=2, features=64, num_of_resblocks=16, res_scale=0.1):
        super().__init__()
        kernel_size = 3
        padding     = kernel_size // 2

        self.layer1 = nn.Conv2d(in_ch, features, kernel_size, padding=padding, bias=False)
        self.layer2 = ModulatedResBlocksModule(features, num_of_resblocks, res_scale)
        self.layer3 = nn.Conv2d(features, features, kernel_size, padding=padding, bias=False)
        self.layer4 = nn.Conv2d(features, out_ch, kernel_size, padding=padding, bias=False)

    def forward(self, input_x, alpha, beta):
        l1_out = self.layer1(input_x)
        l2_out = self.layer2(l1_out, alpha, beta)
        l3_out = self.layer3(l2_out)
        temp   = l3_out + l1_out
        return self.layer4(temp)
