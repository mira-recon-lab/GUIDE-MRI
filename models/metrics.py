import warnings

import numpy as np
import torch
from scipy.ndimage import gaussian_laplace
from scipy.signal import convolve2d
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# Reference-based metrics of the paper (single 2D slice).
#   All metrics use magnitude images with the common coil-support mask applied to
#   both the reference and the reconstruction; no rescaling to the reference.
#   In the paper, NRMSE and PSNR are computed over the whole valid volume, and SSIM,
#   HFEN, LPIPS and GMSD are computed per slice and averaged with valid-pixel weights.
#   data_range (PSNR, SSIM) is the maximum of the masked reference over the whole volume.
def _masked_mag(img, mask):
    return np.abs(img).astype(np.float64) * mask


def nrmse(rec, ref, mask):
    r, g = _masked_mag(rec, mask), _masked_mag(ref, mask)
    return float(np.linalg.norm((r - g).ravel()) / (np.linalg.norm(g.ravel()) + 1e-12))


def psnr(rec, ref, mask, data_range):
    r, g = _masked_mag(rec, mask), _masked_mag(ref, mask)
    return float(peak_signal_noise_ratio(g, r, data_range=data_range))


def ssim(rec, ref, mask, data_range):
    r, g = _masked_mag(rec, mask), _masked_mag(ref, mask)
    return float(structural_similarity(g, r, data_range=data_range))


# HFEN: Laplacian-of-Gaussian (sigma = 1.5) error norm relative to the reference
def hfen(rec, ref, mask, sigma=1.5):
    r, g = _masked_mag(rec, mask), _masked_mag(ref, mask)
    lr = gaussian_laplace(r, sigma=sigma, truncate=4.5) * mask
    lg = gaussian_laplace(g, sigma=sigma, truncate=4.5) * mask
    return float(np.linalg.norm((lr - lg).ravel()) / (np.linalg.norm(lg.ravel()) + 1e-12))


# GMSD: both images normalized by the 99.5th percentile of the reference, 2x2 average
# + downsampling, Prewitt gradients, deviation over the downsampled mask
PREWITT = np.array([[1, 0, -1]] * 3, dtype=np.float64) / 3.0


def _avg2(x):
    x = np.asarray(x, dtype=np.float64)
    h, w = x.shape[0] // 2 * 2, x.shape[1] // 2 * 2
    return x[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def _grad_mag(x):
    gx = convolve2d(x, PREWITT,   mode='same', boundary='fill', fillvalue=0)
    gy = convolve2d(x, PREWITT.T, mode='same', boundary='fill', fillvalue=0)
    return np.sqrt(gx ** 2 + gy ** 2)


def _ref_scale(g):
    pos = g[g > 0]
    return float(np.percentile(pos, 99.5)) if pos.size else float(g.max() or 1.0)


def gmsd(rec, ref, mask, c=0.0026):
    r, g = _masked_mag(rec, mask), _masked_mag(ref, mask)
    scale = _ref_scale(g)
    r, g = r / (scale + 1e-12), g / (scale + 1e-12)
    roi = _avg2(mask) >= 0.5
    mr, mg = _grad_mag(_avg2(r)), _grad_mag(_avg2(g))
    gms = (2 * mr * mg + c) / (mr ** 2 + mg ** 2 + c)
    return float(np.std(gms[roi], ddof=0))


# LPIPS (AlexNet): both images normalized by the 99.5th percentile of the reference,
# clipped to [0, 1] and mapped to [-1, 1]
class LPIPS:
    def __init__(self, device='cpu'):
        import lpips
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.loss_fn = lpips.LPIPS(net='alex', verbose=False).to(device).eval()
        self.device = device

    def __call__(self, rec, ref, mask):
        r, g = _masked_mag(rec, mask), _masked_mag(ref, mask)
        scale = _ref_scale(g)
        to_t = lambda x: (torch.from_numpy(np.clip(x / (scale + 1e-12), 0, 1)).float()
                          [None, None].repeat(1, 3, 1, 1) * 2 - 1).to(self.device)
        with torch.no_grad():
            return float(self.loss_fn(to_t(r), to_t(g)).item())


def evaluate(rec, ref, mask, data_range, lpips_fn):
    return {
        'NRMSE': nrmse(rec, ref, mask),
        'PSNR':  psnr(rec, ref, mask, data_range),
        'SSIM':  ssim(rec, ref, mask, data_range),
        'HFEN':  hfen(rec, ref, mask),
        'LPIPS': lpips_fn(rec, ref, mask),
        'GMSD':  gmsd(rec, ref, mask),
    }
