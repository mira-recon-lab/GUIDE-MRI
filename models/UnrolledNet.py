# --------------------------------------------------------------
# UnrolledNet.py: GUIDE
#   x(0) = A^H y
#   for i = 0 .. K-1:
#       (alpha(i), beta(i)) = G( [phi_B(c), e_i] )         INR-based modulation generator
#       z(i)   = R( x(i); theta, alpha(i), beta(i) )       modulated, weight-shared CNN
#       x(i+1) = (A^H A + lambda I)^{-1} (A^H y + lambda z(i))   CG data consistency
# --------------------------------------------------------------

import torch
import torch.nn as nn

from .modules import GUIDEEmbedder, ModulationGenerator
from .ResNet import ResNet
from .data_consistency import dc_block, Atb_transform, SSDU_kspace_transform
from .utils import rm_bg


# loss: normalized L2 + normalized L1 on the withheld k-space samples (ZS-SSL)
class CustomLoss(nn.Module):
    def __init__(self, scalar=1 / 2, eps=1e-12):
        super().__init__()
        self.scalar = scalar
        self.eps    = eps

    def forward(self, yhat, y):
        return self.scalar * (torch.norm(yhat - y) / (torch.norm(y) + self.eps)) + \
               self.scalar * (torch.norm(yhat - y, p=1) / (torch.norm(y, p=1) + self.eps))


class UnrolledNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # weight-shared CNN denoiser
        self.regularizer = ResNet(
            in_ch=2, out_ch=2,
            features=config.init_features,
            num_of_resblocks=config.nb_res_blocks,
            res_scale=config.res_scale)

        # learnable data-consistency weight, shared across stages
        self.lam = nn.Parameter(torch.tensor([config.lam_init]))

        # INR-based modulation generator
        self.embedder = GUIDEEmbedder(
            coord_dim=config.coord_dim,
            fourier_dim=config.fourier_dim,
            fourier_scale=config.fourier_scale,
            num_iters=config.nb_unroll_blocks,
            iter_emb_dim=config.iter_emb_dim)
        self.generator = ModulationGenerator(
            in_dim=self.embedder.out_dim,
            hidden_dim=config.hidden_dim,
            channels=config.init_features,
            depth=config.depth,
            mod_scale_init=config.mod_scale_init)

    def generate_modulation(self, coords, ii, nx, ny):
        """Gain / bias fields for unrolled stage ii -> two (B, C, nx, ny) tensors."""
        B = coords.shape[0]
        iter_ids = torch.full((B,), ii, dtype=torch.long, device=coords.device)
        alpha, beta = self.generator(self.embedder(coords, iter_ids))   # (B, N, C)
        C = alpha.shape[-1]
        alpha = alpha.permute(0, 2, 1).reshape(B, C, nx, ny)
        beta  = beta.permute(0, 2, 1).reshape(B, C, nx, ny)
        return alpha, beta

    def forward(self, csm, kdata, mask_trn, mask_lss, coords):
        """
        csm      : (B, nc, nx, ny) complex
        kdata    : (B, nc, nx, ny) complex
        mask_trn : (B, nx, ny)  sampling set used for data consistency
        mask_lss : (B, nx, ny)  sampling set where the loss k-space is evaluated
        coords   : (B, nx*ny, 3) normalized (x, y, z)
        returns  : image (B, 2, nx, ny) [real, imag],  k-space on mask_lss (B, nc, nx, ny)
        """
        atb = Atb_transform(kdata, csm, mask_trn)
        x   = atb
        _, _, nx, ny = atb.shape

        for ii in range(self.config.nb_unroll_blocks):
            alpha, beta = self.generate_modulation(coords, ii, nx, ny)
            z   = self.regularizer(x.float(), alpha, beta)
            rhs = atb + self.lam * z
            x   = dc_block(rhs, csm, mask_trn, self.lam, self.config)

        x = rm_bg(x, csm)
        kspace_output = SSDU_kspace_transform(x, csm, mask_lss)
        return x, kspace_output
