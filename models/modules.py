# --------------------------------------------------------------
# modules.py
# fft2c / ifft2c      : Centered, unitary 2D Fourier transforms
# FourierEmbedder     : Fixed random Fourier encoding phi_B(c)
# GUIDEEmbedder       : [phi_B(c), e_i] generator input
# ModulationGenerator : Shared MLP + gain / bias heads (alpha, beta)
# ModulatedResBlock   : Residual module with input feature modulation
# --------------------------------------------------------------

import math

import torch
import torch.nn as nn


# Centered FFT / IFFT (unitary)
def fft2c(img):
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.fftshift(img, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1))


def ifft2c(k):
    return torch.fft.ifftshift(
        torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1))


# Fixed random Fourier encoding: phi_B(c) = [sin(2*pi*B^T c), cos(2*pi*B^T c)]
class FourierEmbedder(nn.Module):
    def __init__(self, input_dim=3, mapping_size=32, scale=1.0):
        super().__init__()
        # B ~ N(0, sigma_B^2), sampled once and held fixed
        self.B = nn.Parameter(torch.randn(input_dim, mapping_size) * scale,
                              requires_grad=False)

    def forward(self, x):
        x_proj = (2.0 * math.pi * x) @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


# Generator input: Fourier-encoded coordinates + learned iteration embedding
class GUIDEEmbedder(nn.Module):
    def __init__(self, coord_dim=3, fourier_dim=32, fourier_scale=1.0,
                 num_iters=8, iter_emb_dim=16):
        super().__init__()
        self.spatial_emb = FourierEmbedder(coord_dim, fourier_dim, fourier_scale)
        self.iter_emb    = nn.Embedding(num_iters, iter_emb_dim)
        self.out_dim     = 2 * fourier_dim + iter_emb_dim

    def forward(self, coords, iter_idx):
        # coords: (B, N, 3),  iter_idx: (B,)
        n_pix  = coords.shape[1]
        s_feat = self.spatial_emb(coords)                                  # (B, N, 2M)
        t_feat = self.iter_emb(iter_idx).unsqueeze(1).expand(-1, n_pix, -1) # (B, N, T)
        return torch.cat([s_feat, t_feat], dim=-1)


# INR-based modulation generator
#   alpha = 1 + eta * d_alpha,  beta = eta * d_beta
#   Heads are zero-initialized -> identity modulation at initialization.
class ModulationGenerator(nn.Module):
    def __init__(self, in_dim, hidden_dim, channels, depth, mod_scale_init=0.01):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)]
        self.backbone   = nn.Sequential(*layers)
        self.alpha_head = nn.Linear(hidden_dim, channels)
        self.beta_head  = nn.Linear(hidden_dim, channels)
        self.eta        = nn.Parameter(torch.tensor([mod_scale_init]))

        for head in (self.alpha_head, self.beta_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, x):
        feat  = self.backbone(x)
        alpha = 1.0 + self.eta * self.alpha_head(feat)
        beta  = self.eta * self.beta_head(feat)
        return alpha, beta


# Residual module:  h + rho * C2( ReLU( C1( alpha * h + beta ) ) )
class ModulatedResBlock(nn.Module):
    def __init__(self, features=64, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, kernel_size, padding=kernel_size // 2, bias=False)
        self.relu  = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(features, features, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x, alpha, beta):
        out = alpha * x + beta              # modulation before the first convolution
        out = self.relu(self.conv1(out))
        return self.conv2(out)


class ModulatedResBlocksModule(nn.Module):
    def __init__(self, features=64, num_blocks=16, res_scale=0.1):
        super().__init__()
        self.res_scale = res_scale
        self.layers = nn.ModuleList(
            [ModulatedResBlock(features) for _ in range(num_blocks)])

    def forward(self, x, alpha, beta):
        # the same (alpha, beta) fields are shared by every module within an iteration
        for layer in self.layers:
            x = x + layer(x, alpha, beta) * self.res_scale
        return x
