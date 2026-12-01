# GUIDE: Iteration- and Coordinate-Adaptive Feature Modulation for Zero-Shot Self-Supervised Accelerated MRI Reconstruction

## GUIDE Overview

GUIDE (**G**uiding **U**nrolled networks with **I**mplicit **D**ynamic **E**mbeddings) is a zero-shot, scan-specific feature modulation framework that reconstructs accelerated MRI from a single undersampled acquisition without relying on fully sampled training data.

Scan-specific self-supervised methods rely on a compact CNN denoiser whose weights are shared across unrolled iterations. Standard convolution applies **spatially invariant** filtering, and weight sharing enforces **identical denoising at every iteration**, ignoring both the spatial heterogeneity of coil-geometry noise amplification and the progressive evolution of image quality over iterations. GUIDE removes both invariances with a single mechanism: a compact **coordinate- and iteration-conditioned MLP (INR)** generates spatially varying, channel-wise **gain and bias fields** that transform the intermediate features of the shared CNN. The modulation is initialized to the identity and optimized end-to-end with the network under the **zero-shot self-supervised (ZS-SSL)** objective, adding only a modest parameter overhead.

<img src="figs/fig1.png" align="center" width="900px"> <br>

*Overview of GUIDE. (a) The image-domain unrolled network alternates a weight-shared residual CNN denoiser with conjugate-gradient data consistency. (b) The INR-based generator combines fixed Fourier-encoded spatial coordinates with a learned iteration embedding to generate channel-wise gain and bias fields through a shared MLP. (c) Element-wise modulation of a representative feature channel, where h, α, β, and h̃ denote the input feature map, gain field, bias field, and modulated feature map. The generated fields are applied before the first convolution of each residual module and shared across modules within each iteration.*

<img src="figs/fig2.png" align="center" width="900px"> <br>

*MPRAGE reconstruction with 2D CAIPIRINHA undersampling at R = 12 with ACS (a) and R = 16 with ACS (b). Within each group, the top row shows the fully sampled reference and reconstructions, the middle row shows the magnitude error maps (×20), and the bottom panels show enlarged views of the two color-coded regions of interest.*

<img src="figs/fig3.png" align="center" width="900px"> <br>

*Downstream diffusion MRI maps from prospectively accelerated R = 5 data reconstructed with SENSE, ZS-SSL, and GUIDE. (a) Directionally encoded FA maps. (b) Second-fiber orientation maps (f2 > 0.05) overlaid on reconstructed b = 0 images.*

## Installation

Dependencies:

| Package | Version |
|---------|---------|
| Python  | 3.10.19 |
| PyTorch | 2.4.1   |
| NumPy   | 1.26.4  |
| scikit-image | 0.25.2 |
| lpips   | 0.1.4   |

```
pip install torch==2.4.1 numpy==1.26.4 scipy matplotlib scikit-image==0.25.2 lpips==0.1.4
```

## How to use

Testing can be performed by running `GUIDE_inference.ipynb`. Prior to running, set the paths and parameters at the top of the notebook:

```python
save_path  = './'
model_name = save_path + 'GUIDE.weights.h5'           # Path to trained model weights
zsssl_name = save_path + 'ZS-SSL.weights.h5'          # ZS-SSL baseline weights (visual comparison)
res_name   = save_path + 'results/GUIDE_results.mat'  # Output path
data_path  = './data'                                 # Data directory

target_slice = 90   # Slice index to reconstruct
```

The provided weights were trained scan-specifically on a 3D MPRAGE brain volume (256 × 192 × 256, 24 virtual coils) retrospectively undersampled with a 2D CAIPIRINHA pattern at R = 16 with a 24 × 24 ACS region. The `data` directory contains slice 90 of this scan:

| File | Description |
|------|-------------|
| `data/kdata/kdata_R16_z090.npy` | Undersampled multi-coil k-space `(nc, nx, ny)` |
| `data/csm/csm_z090.npy` | ESPIRiT coil sensitivity maps `(nc, nx, ny)` |
| `data/mask/mask_R16_z090.npy` | Sampling mask `(nx, ny)` |
| `data/gt/img_gt_z090.npy` | Fully sampled reference image `(nx, ny)` |
| `data/scale/kspace_rescale_R16.npy` | K-space normalization factor (99.99th percentile of \|k\| over the whole volume) |
| `data/scale/gt_scale_R16.npy` | Error-map display scale (99.5th percentile of the masked reference over the whole volume) |
| `data/scale/gt_max_R16.npy` | Data range for PSNR and SSIM (maximum of the masked reference over the whole volume) |

The notebook displays the zero-filled input (A<sup>H</sup>y), the ZS-SSL and GUIDE reconstructions, the reference, and the GUIDE error map. `ZS-SSL.weights.h5` holds the ZS-SSL baseline trained on the same scan (CNN denoiser and data-consistency weight only); it is run through the same network with the modulation generator left at its identity initialization (α = 1, β = 0), which is exactly the unmodulated ZS-SSL network.

The notebook reports NRMSE, PSNR, SSIM, HFEN, LPIPS, and GMSD for the GUIDE reconstruction of the slice using the evaluation protocol of the paper (`models/metrics.py`): magnitude images with the common coil-support mask, no rescaling to the reference, and volume-level data range for PSNR and SSIM. The paper tables report NRMSE and PSNR over the whole valid volume and valid-pixel-weighted slice averages of the other metrics, so single-slice values differ from the tables. LPIPS uses AlexNet, whose ImageNet weights are downloaded by torchvision on first use.

The notebook saves results to a `.mat` file containing:
- `im_recon`: Reconstructed complex image `(nx, ny)`
