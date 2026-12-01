import numpy as np
import torch


# Remove background using coil sensitivity map
def rm_bg(img, csm):
    rcsm  = torch.sum(torch.abs(csm), dim=1, keepdim=True)
    cmask = (rcsm > 0).float()
    return cmask * img


# Normalized (x, y, z) coordinates of one slice, c in [0, 1]^3  ->  (nx*ny, 3)
def make_coords(nx, ny, nz, z_index):
    X, Y = np.mgrid[0:nx, 0:ny]
    x = X.reshape(-1).astype(np.float32)
    y = Y.reshape(-1).astype(np.float32)
    z = np.full_like(x, fill_value=z_index, dtype=np.float32)
    if nx > 1:
        x /= (nx - 1)
    if ny > 1:
        y /= (ny - 1)
    if nz > 1:
        z /= (nz - 1)
    return np.stack([x, y, z], axis=1)
