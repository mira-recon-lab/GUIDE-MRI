# -----------------------------------------------------
# config.py: GUIDE Hyperparameter & Scan Configuration
# -----------------------------------------------------

from types import SimpleNamespace


def get_config(
    # Scan Geometry: 2D slice size, number of slices, and coils
    nx: int = 256,
    ny: int = 192,
    nz: int = 256,
    nc: int = 24,

    # INR-based modulation generator
    coord_dim      = 3,      # (x, y, z) normalized to [0, 1]
    fourier_dim    = 32,     # M: number of random Fourier frequencies (phi_B has 2M entries)
    fourier_scale  = 1.0,    # sigma_B: std of the fixed random frequency matrix B
    iter_emb_dim   = 16,     # dimension of the learned iteration embedding e_i
    hidden_dim     = 256,
    depth          = 3,      # number of hidden linear layers in the shared MLP
    mod_scale_init = 0.01,   # eta_0: initial value of the learnable modulation scale

    # Unrolled Reconstruction Network
    CG_Iter          = 10,
    init_features    = 64,   # C: feature channels of the CNN denoiser
    nb_res_blocks    = 16,   # L: residual modules
    nb_unroll_blocks = 8,    # K: unrolled stages
    res_scale        = 0.1,  # rho: fixed residual scale
    lam_init         = 0.05, # initial data-consistency weight lambda

    # K-space is partitioned into training, loss, and validation masks (ZS-SSL)
    num_reps  = 25,
    rho_val   = 0.2,
    rho_train = 0.4,

    # training schedule and hyperparameters
    batch_size    = 12,
    lr            = 1e-4,
    num_epochs    = 500,
    stop_training = 20,      # early-stopping patience (epochs)
) -> SimpleNamespace:

    cfg = SimpleNamespace(
        nx=nx, ny=ny, nz=nz, nc=nc,
        coord_dim=coord_dim,
        fourier_dim=fourier_dim,
        fourier_scale=fourier_scale,
        iter_emb_dim=iter_emb_dim,
        hidden_dim=hidden_dim,
        depth=depth,
        mod_scale_init=mod_scale_init,
        CG_Iter=CG_Iter,
        init_features=init_features,
        nb_res_blocks=nb_res_blocks,
        nb_unroll_blocks=nb_unroll_blocks,
        res_scale=res_scale,
        lam_init=lam_init,
        num_reps=num_reps,
        rho_val=rho_val,
        rho_train=rho_train,
        batch_size=batch_size,
        lr=lr,
        num_epochs=num_epochs,
        stop_training=stop_training,
    )

    return cfg
