# ------------------------------------------------------
# data_consistency.py: Physics-Based Data Consistency (DC) Layer
#   x = (A^H A + lambda I)^{-1} (A^H y + lambda z), solved with conjugate gradients
# ------------------------------------------------------

import torch

from .modules import fft2c, ifft2c


class data_consistency:
    def __init__(self, csm, mask):
        self.csm  = csm     # (nc, nx, ny)
        self.mask = mask    # (nx, ny)

    # Forward Operator:  Image (nx, ny) -> masked multi-coil k-space (nc, nx, ny)
    def E_Op(self, img):
        return fft2c(self.csm * img.unsqueeze(0)) * self.mask.unsqueeze(0)

    # Adjoint Operator:  masked multi-coil k-space (nc, nx, ny) -> Image (nx, ny)
    def Eh_Op(self, kdata):
        return (ifft2c(kdata) * torch.conj(self.csm)).sum(dim=0)

    # Normal Operator (E^H E + mu I) x
    def EhE_Op(self, img, mu):
        return self.Eh_Op(self.E_Op(img)) + mu * img


def zdot_reduce_sum(input_x, input_y):
    return (torch.conj(input_x) * input_y).sum().real


def conjgrad(rhs, csm, mask, mu, config):
    """CG solve of (E^H E + mu I) x = rhs for one slice. rhs: (2, nx, ny) real/imag."""
    Encoder = data_consistency(csm, mask)
    rhs = torch.complex(rhs[0], rhs[1])
    mu  = mu.type(torch.complex64)
    x   = torch.zeros_like(rhs)
    r, p  = rhs, rhs
    rsold = zdot_reduce_sum(r, r)
    eps   = 1e-12       # guards 0/0 on all-zero slices
    for _ in range(config.CG_Iter):
        Ap    = Encoder.EhE_Op(p, mu)
        alpha = rsold / (zdot_reduce_sum(p, Ap) + eps)
        x     = x + alpha * p
        r     = r - alpha * Ap
        rsnew = zdot_reduce_sum(r, r)
        beta  = rsnew / (rsold + eps)
        rsold = rsnew
        p     = beta * p + r
    return torch.stack([x.real, x.imag], dim=0)


def dc_block(rhs, csm, mask, mu, config):
    return torch.stack(
        [conjgrad(rhs[b], csm[b], mask[b], mu, config) for b in range(rhs.shape[0])], dim=0)


# A^H y :  (B, nc, nx, ny) k-space -> (B, 2, nx, ny) real/imag image
def Atb_transform(kdata, csm, mask):
    atb = torch.sum(torch.conj(csm) * ifft2c(mask.unsqueeze(1) * kdata), dim=1)
    return torch.stack([atb.real, atb.imag], dim=1)


# Network output image -> k-space at the loss locations (for the self-supervised loss)
def SSDU_kspace_transform(nw_output, csm, mask):
    out = []
    for b in range(nw_output.shape[0]):
        img = torch.complex(nw_output[b, 0], nw_output[b, 1])
        out.append(data_consistency(csm[b], mask[b]).E_Op(img))
    return torch.stack(out, dim=0)
