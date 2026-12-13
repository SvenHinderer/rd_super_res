"""
Definition of all experiments with their tables and figures (the paper shows a selection of these).

Each experiment has a name and a list of gin bindings that are applied on top of configs/config.gin, whose
default is the reference model R0 (DPSWIN, W = 64, zero-padding, log-compression, RMSE loss, one input frame).
An experiment is trained once for each of its seeds, as the run <name>_s<seed> in <output_dir>/<name>_s<seed>.

    python experiments.py groups              # list the groups of runs
    python experiments.py list core frames    # list the runs of groups, of single experiments or 'all'
    python experiments.py binds r0_s1         # show the gin bindings of a run

Start runs with scripts/run.sh, see README.md.
"""

import sys

# seeds of the experiments that are repeated to estimate the run-to-run variation
SEEDS = (1, 2, 3, 4, 5)

GROUPS = {}  # group -> names of its experiments
_BINDS = {}  # name of the experiment -> gin bindings
_SEEDS = {}  # name of the experiment -> seeds


def _add(group, name, *binds, seeds=(1,)):
    if name in _BINDS:
        raise ValueError(f"Experiment '{name}' is defined twice!")
    _BINDS[name] = list(binds)
    _SEEDS[name] = tuple(seeds)
    GROUPS.setdefault(group, []).append(name)


# ======================================================================================================
# Experiments
# ======================================================================================================

SWIN_2D = "model_name = 'SwinIR+2DWin'"
PIXEL_SHUFFLE = ("zero_padding = False", "upsampling_type = 'shuffle'")
LANCZOS = "interpolation_upsampling.method = 'lanczos3'"
FACTOR_4 = "sampling_rate = 4"


def _add_baselines(group, gains, *binds, suffix=""):
    """
    Non-learned baselines for each gain (baseline_gain in configs/config.gin): zero-padded FFT, bicubic (Keys)
    and Lanczos-3 interpolation (models/baselines.py), named <method><suffix> for gain 1, else
    <method><suffix>_g<gain>.
    """
    for gain in gains:
        tag = suffix if gain == 1 else f"{suffix}_g{gain:g}"
        gain_bind = f"baseline_gain = {gain}"
        _add(group, f"zpfft{tag}", *binds, "model_name = 'Identity'", gain_bind)
        _add(group, f"bicubic{tag}", *binds, "model_name = 'Interpolation'", "zero_padding = False", gain_bind)
        _add(group, f"lanczos{tag}", *binds, "model_name = 'Interpolation'", LANCZOS, "zero_padding = False", gain_bind)


# ---- core: baselines and the runs that are repeated with several seeds -------------------------------
_add_baselines("core", (1.0, 2.0, 4.0))
_add("core", "unet", "model_name = 'UNet'", seeds=SEEDS)
# U-Net with the number of floating-point operations of R0 (31.6 G instead of 2.0 G, 13.3 M parameters)
_add("core", "unet_flops", "model_name = 'UNet'", "UNet.base_filters = 84", seeds=SEEDS)
_add("core", "r0", seeds=SEEDS)
# 2D SWIN with W = 8: the same number of operations as R0 (31 G), W = 32 needs 83 G (windows group)
_add("core", "swin2d_w8", SWIN_2D, "SwinIR.window_size = 8", seeds=SEEDS)

# ---- resnet: ResNet of the code of C. Jiang (models/resnet.py) without instance normalization (it removes
# the level of the map), 11 residual blocks. F = 16 filters: the parameters of R0 (0.86 M, R0: 0.85 M; 1.9 G operations),
# F = 66: its operations (31.1 G, 14.6 M parameters).
RESNET = "model_name = 'ResNet'"
_add("resnet", "resnet", RESNET, seeds=SEEDS)
_add("resnet", "resnet_flops", RESNET, "ResNet.filters = 66", seeds=SEEDS)

# ---- windows: attention windows, window sizes W and spatial dimension extension ----------------------
for _w in (4, 8, 16, 32, 128, 256):
    _add("windows", f"dpswin_w{_w}", f"SwinIR.window_size = {_w}")
for _w in (8, 16, 32, 64):
    _add("windows", f"dpswin_ps_w{_w}", *PIXEL_SHUFFLE, f"SwinIR.window_size = {_w}")
for _w in (4, 16, 32, 64):
    _add("windows", f"swin2d_w{_w}", SWIN_2D, f"SwinIR.window_size = {_w}")
for _w in (8, 16):
    _add("windows", f"swin2d_ps_w{_w}", SWIN_2D, *PIXEL_SHUFFLE, f"SwinIR.window_size = {_w}")

# ---- shift: DPSWIN without shifted windows ------------------------------------------------------------
for _w in (8, 16, 32):
    _add("shift", f"dpswin_noshift_w{_w}", f"SwinIR.window_size = {_w}", "SwinIR.shift_windows = False")


# ---- cfar: RMSE + CFAR loss ---------------------------------------------------------------------------
def _cfar(loss_type, k_sigmoid, weight, *extra):
    return (
        "Trainer.loss_names = ['rmse', 'ca_cfar']",
        f"Trainer.loss_weights = [0.5, {weight}]",
        "Trainer.loss_transform_data_back = [False, True]",
        f"CaCfarLoss.loss_type = '{loss_type}'",
        f"CaCfarLoss.k_sigmoid = {k_sigmoid}",
        *extra,
    )


for _loss_type, _tag in (("bce", "bce"), ("kl_div", "kld")):
    for _k, _weight in ((0.1, 0.5), (1, 0.5), (1, 5), (1, 50)):
        _add("cfar", f"cfar_{_tag}_k{_k}_l{_weight}", *_cfar(_loss_type, float(_k), _weight))
for _weight in (0.5, 5, 50):
    _add("cfar", f"cfar_mse_k1_l{_weight}", *_cfar("mse", 1.0, _weight))
for _weight in (0.005, 0.05, 0.5):
    _add("cfar", f"cfar_mse_nosig_l{_weight}", *_cfar("mse", 1.0, _weight, "CaCfarLoss.omit_sigmoid = True"))

# ---- cfar_variants: soft thresholds t1 and t2 (t3 is used by the runs of the group 'cfar') -----------
for _loss_type in ("bce", "mse"):
    for _variant in (1, 2):
        _add(
            "cfar_variants",
            f"cfar_{_loss_type}_t{_variant}",
            *_cfar(_loss_type, 1.0, 0.5, f"CaCfarLoss.variant = {_variant}"),
        )

# ---- cfar_balance: class-balanced binary cross entropy: weight of the bins of the target class (hard CA-CFAR
# decision of the high-res. map); 'balanced': (bins without target) / (bins with target) of each map, about 60
for _pos_weight, _tag in ((2.0, "pw2"), (10.0, "pw10"), ("'balanced'", "balanced")):
    _add("cfar_balance", f"cfar_bce_{_tag}", *_cfar("bce", 1.0, 0.5, f"CaCfarLoss.pos_weight = {_pos_weight}"))

# ---- wlsd: weighted LSD loss instead of the RMSE loss -------------------------------------------------
for _beta in (0.2, 0.3, 0.5):
    for _weight in (0.1, 1):
        _add(
            "wlsd",
            f"wlsd_b{_beta}_l{_weight}",
            "Trainer.loss_names = ['weighted_lsd']",
            f"Trainer.loss_weights = [{_weight}]",
            "Trainer.loss_transform_data_back = [True]",
            f"WeightedLsdLoss.exponent_power_law = {_beta}",
        )

# ---- compression: magnitude compression ---------------------------------------------------------------
LINEAR = "compression_type = None"
POWER_LAW = "compression_type = 'power_law'"
SOFTPLUS = "SwinIR.softplus_output = True"
LSD_LOSS = (
    "Trainer.loss_names = ['lsd']",
    "Trainer.loss_weights = [1.0]",
    "Trainer.loss_transform_data_back = [True]",
)
_add("compression", "lin_rmse_l0.1", LINEAR, "Trainer.loss_weights = [0.1]")
_add("compression", "lin_rmse_l1", LINEAR)
_add("compression", "lin_sp_rmse_l0.1", LINEAR, SOFTPLUS, "Trainer.loss_weights = [0.1]")
_add("compression", "lin_sp_lsd", LINEAR, SOFTPLUS, *LSD_LOSS)
_add("compression", "pow_rmse", POWER_LAW)
# seed 1 collapsed in the first epoch (dead softplus: outputs about 1e-12 everywhere, the gradient of the RMSE loss
# through the softplus vanishes), seed 2 is used
_add("compression", "pow_sp_rmse", POWER_LAW, SOFTPLUS, seeds=(2,))
_add("compression", "pow_sp_lsd", POWER_LAW, SOFTPLUS, *LSD_LOSS)

# ---- factor4: super-resolution factor 4 (a quarter of the bandwidth and of the chirps) ----------------
_add_baselines("factor4", (1.0, 4.0, 16.0), FACTOR_4, suffix="_x4")
_add("factor4", "unet_x4", FACTOR_4, "model_name = 'UNet'")

# ---- classical: non-learned bandwidth extrapolation with a sparse model (l1), see models/classical.py --
# Without gain and with the gain that brings the noise to the level of the high-res. map: a completed frame
# carries noise only in the recorded block, so that its noise floor is 0.94 dB (factor 2) or 4.83 dB (factor 4)
# below the high-res. map (models/classical.py, noise_level_gain). The weight alpha was chosen on the validation
# set for each factor (lowest LSD without gain; configs/config.gin for factor 2).
ALPHA_X4 = "L1Extrapolation.alpha = 0.03"
GAIN_2, GAIN_4 = "baseline_gain = 1.114", "baseline_gain = 1.743"  # noise_level_gain(2) and (4)
_add("classical", "l1", "model_name = 'L1'")
_add("classical", "l1_g1.114", "model_name = 'L1'", GAIN_2)
_add("classical", "l1_x4", FACTOR_4, "model_name = 'L1'", ALPHA_X4)
_add("classical", "l1_x4_g1.743", FACTOR_4, "model_name = 'L1'", ALPHA_X4, GAIN_4)
_add("factor4", "r0_x4", FACTOR_4)

# ---- size: model sizes between the U-Net and R0, for the comparison of quality and cost -----------------
# U-Net: 21 filters ('unet', 2.0 G operations), 42 (7.9 G), 84 ('unet_flops', 31.6 G)
# DPSWIN: C = 24 (2.9 G), 48 (9.0 G), 96 ('r0', 31.4 G); 3 instead of 2 RSTBs (12 instead of 8 Swin
# transformer layers, C = 96: 45.8 G, 1.24 M parameters), because R0 does not overfit yet
_add("size", "unet_f42", "model_name = 'UNet'", "UNet.base_filters = 42")
_add("size", "dpswin_c48", "SwinIR.embed_dim = 48")
_add("size", "dpswin_c24", "SwinIR.embed_dim = 24")
_add("size", "dpswin_rstb3", "SwinIR.depths = [4, 4, 4]")

# ---- frames: number of low-resolution input frames ----------------------------------------------------
for _k in (2, 4, 8):
    _add("frames", f"frames{_k}", f"num_input_frames = {_k}")

# ---- combined: the phase as input, and R0 with the changes that improved the validation metrics -------
# R0 with the cosine and the sine of the phase of the input frame as further input channels (the information
# of the l1 extrapolation); 'combined': 3 RSTBs, W = 256, the weighted LSD loss (beta = 0.3) with the BCE
# CFAR loss (xi = 1, lambda = 0.5), one input frame (the resolution test needs one frame; more frames gave
# only a small gain); 'combined_phase': the same with the phase as input
PHASE = "phase_input = True"
COMBINED = (
    "SwinIR.depths = [4, 4, 4]",
    "SwinIR.window_size = 256",
    "Trainer.loss_names = ['weighted_lsd', 'ca_cfar']",
    "Trainer.loss_weights = [1.0, 0.5]",
    "Trainer.loss_transform_data_back = [True, True]",
    "WeightedLsdLoss.exponent_power_law = 0.3",
    "CaCfarLoss.loss_type = 'bce'",
    "CaCfarLoss.k_sigmoid = 1.0",
)
_add("combined", "r0_phase", PHASE)
_add("combined", "combined", *COMBINED)
_add("combined", "combined_phase", *COMBINED, PHASE)


# ======================================================================================================
# Access to the runs
# ======================================================================================================


def run_id(name, seed):
    return f"{name}_s{seed}"


def seeds_of(name):
    return _SEEDS[name]


def run_ids_of(name):
    """Run ids of all seeds of an experiment."""
    return [run_id(name, seed) for seed in _SEEDS[name]]


# run id -> gin bindings
RUNS = {
    run_id(name, seed): [*binds, f"experiment.seed = {seed}"] for name, binds in _BINDS.items() for seed in _SEEDS[name]
}


def select(selection):
    """
    Run ids for a list of groups, experiment names, run ids or 'all', without duplicates and in the
    order of their definition.
    """
    selected = set()
    for item in selection:
        if item == "all":
            selected.update(RUNS)
        elif item in GROUPS:
            selected.update(rid for name in GROUPS[item] for rid in run_ids_of(name))
        elif item in _BINDS:
            selected.update(run_ids_of(item))
        elif item in RUNS:
            selected.add(item)
        else:
            raise ValueError(
                f"'{item}' is neither a group ({', '.join(GROUPS)}), 'all', nor the name of an experiment or run."
            )
    return [rid for rid in RUNS if rid in selected]


# ======================================================================================================
# Tables, see scripts/make_tables.py for the available columns
# ======================================================================================================
# A table has label columns, metric columns and rows. A row is either a string (title of a section)
# or a tuple (labels, name of the experiment). Experiments with several seeds are shown as
# mean +- standard deviation. The best value of each column is bold, in the whole table or, with
# "best_per_section": True, in each section separately.

TABLES = {}

TABLES["baselines"] = {
    "caption": "Comparison with non-learned baselines (zero-padded FFT, bicubic and Lanczos-3 interpolation, and "
    "classical bandwidth extrapolation with a sparse model), a convolutional U-Net and a ResNet.",
    "label_columns": ["Method"],
    "columns": ["rmse", "nmse", "lsd", "wlsd", "offset", "iou3", "pd", "fp", "params", "flops", "time"],
    "rows": [
        (["Zero-padded FFT"], "zpfft"),
        (["Zero-padded FFT, gain 2"], "zpfft_g2"),
        (["Zero-padded FFT, gain 4"], "zpfft_g4"),
        (["Bicubic interpolation"], "bicubic"),
        (["Bicubic interpolation, gain 2"], "bicubic_g2"),
        (["Bicubic interpolation, gain 4"], "bicubic_g4"),
        (["Lanczos interpolation"], "lanczos"),
        (["Lanczos interpolation, gain 2"], "lanczos_g2"),
        (["Lanczos interpolation, gain 4"], "lanczos_g4"),
        ([r"$\ell_1$ extrapolation"], "l1"),
        ([r"$\ell_1$ extrapolation, gain 1.11"], "l1_g1.114"),
        (["U-Net"], "unet"),
        (["U-Net, operations as $R_0$"], "unet_flops"),
        (["ResNet"], "resnet"),
        (["ResNet, operations as $R_0$"], "resnet_flops"),
        (["2D SWIN, $W=8$"], "swin2d_w8"),
        (["DPSWIN, $W=64$ ($R_0$)"], "r0"),
    ],
}

TABLES["windows"] = {
    "caption": "Different attention windows, window sizes $W$, and spatial dimension extension methods.",
    "label_columns": ["$W$"],
    "columns": ["iou2", "iou3", "rmse", "nmse", "lsd", "wlsd", "pd", "fp", "params", "flops", "time", "mem"],
    "rows": [
        "DPSWIN -- zero-padding",
        *[([str(w)], "r0" if w == 64 else f"dpswin_w{w}") for w in (4, 8, 16, 32, 64, 128, 256)],
        "DPSWIN -- pixel-shuffle",
        *[([str(w)], f"dpswin_ps_w{w}") for w in (8, 16, 32, 64)],
        "2D SWIN -- zero-padding",
        *[([str(w)], f"swin2d_w{w}") for w in (4, 8, 16, 32, 64)],
        "2D SWIN -- pixel-shuffle",
        *[([str(w)], f"swin2d_ps_w{w}") for w in (8, 16)],
    ],
}

TABLES["shift"] = {
    "caption": "DPSWIN with and without shifted windows. With $W=256$ no window is shifted (dual-path attention).",
    "label_columns": ["$W$", "Shift"],
    "columns": ["iou2", "iou3", "rmse", "nmse", "lsd", "wlsd", "pd", "fp"],
    "rows": [
        *[
            row
            for w in (8, 16, 32)
            for row in (([str(w), "yes"], f"dpswin_w{w}"), ([str(w), "no"], f"dpswin_noshift_w{w}"))
        ],
        (["64 ($R_0$)", "range"], "r0"),
        (["256 (DP)", "no"], "dpswin_w256"),
    ],
}

TABLES["cfar"] = {
    "caption": "CFAR losses in combination with the RMSE loss. The MSE versions where $\\xi$ is "
    "``--'' skip the sigmoid.",
    "label_columns": ["Loss", "$\\xi$", "$\\lambda_{CFAR}$"],
    "columns": ["iou2", "iou3", "rmse", "nmse", "lsd", "wlsd", "pd", "fp"],
    "rows": [
        *[
            ([tag.upper(), str(k), str(weight)], f"cfar_{tag}_k{k}_l{weight}")
            for tag in ("bce", "kld")
            for k, weight in ((0.1, 0.5), (1, 0.5), (1, 5), (1, 50))
        ],
        *[(["MSE", "1", str(weight)], f"cfar_mse_k1_l{weight}") for weight in (0.5, 5, 50)],
        *[(["MSE", "--", str(weight)], f"cfar_mse_nosig_l{weight}") for weight in (0.005, 0.05, 0.5)],
        (["$R_0$", "--", "--"], "r0"),
    ],
}

TABLES["cfar_variants"] = {
    "caption": "Soft thresholds $t^1$, $t^2$ and $t^3$ of the CFAR loss with $\\xi=1$ and $\\lambda_{CFAR}=0.5$.",
    "label_columns": ["Loss", "Threshold"],
    "columns": ["iou2", "iou3", "rmse", "nmse", "lsd", "wlsd", "pd", "fp"],
    "rows": [
        *[
            ([tag.upper(), f"$t^{variant}$"], f"cfar_{tag}_k1_l0.5" if variant == 3 else f"cfar_{tag}_t{variant}")
            for tag in ("bce", "mse")
            for variant in (1, 2, 3)
        ],
        (["$R_0$", "--"], "r0"),
    ],
}

TABLES["cfar_balance"] = {
    "caption": "Class balancing of the BCE CFAR loss ($\\xi=1$, $\\lambda_{CFAR}=0.5$) with the weight "
    "$w_+$ of the bins of the target class (CA-CFAR detections of the high-resolution map). Balanced: both classes "
    "have the same total weight in each map.",
    "label_columns": ["$w_+$"],
    "columns": ["iou2", "iou3", "rmse", "nmse", "lsd", "wlsd", "pd", "fp"],
    "rows": [
        (["1 (none)"], "cfar_bce_k1_l0.5"),
        (["2"], "cfar_bce_pw2"),
        (["10"], "cfar_bce_pw10"),
        (["balanced"], "cfar_bce_balanced"),
        (["$R_0$"], "r0"),
    ],
}

TABLES["wlsd"] = {
    "caption": "Training with the weighted LSD loss instead of the RMSE loss ($R_0$).",
    "label_columns": ["$\\beta$", "$\\lambda_{wLSD}$"],
    "columns": ["iou2", "iou3", "rmse", "nmse", "lsd", "wlsd", "pd", "fp"],
    "rows": [
        *[([str(beta), str(weight)], f"wlsd_b{beta}_l{weight}") for beta in (0.2, 0.3, 0.5) for weight in (0.1, 1)],
        (["$R_0$", "--"], "r0"),
    ],
}

TABLES["compression"] = {
    "caption": "Effect of the magnitude compression of the range-Doppler bins. S+: softplus at the output.",
    "label_columns": ["Compression", "S+", "$\\lambda_{RMSE}$", "$\\lambda_{LSD}$"],
    "columns": ["iou2", "iou3", "rmse", "nmse", "lsd", "wlsd", "pd", "fp"],
    "rows": [
        (["lin", "no", "0.1", "--"], "lin_rmse_l0.1"),
        (["lin", "no", "1", "--"], "lin_rmse_l1"),
        (["lin", "yes", "0.1", "--"], "lin_sp_rmse_l0.1"),
        (["lin", "yes", "--", "1"], "lin_sp_lsd"),
        (["pow", "no", "1", "--"], "pow_rmse"),
        (["pow", "yes", "1", "--"], "pow_sp_rmse"),
        (["pow", "yes", "--", "1"], "pow_sp_lsd"),
        (["log ($R_0$)", "no", "1", "--"], "r0"),
    ],
}

TABLES["input"] = {
    "caption": "Number of low-resolution input frames (100\\,ms apart), the phase of the low-resolution map as "
    "additional input, a third RSTB, and the combined model (3 RSTBs, $W=256$, weighted LSD loss and BCE CFAR "
    "loss) without and with the phase.",
    "label_columns": ["Model"],
    "columns": ["iou2", "iou3", "rmse", "nmse", "lsd", "wlsd", "pd", "fp", "params", "flops", "time"],
    "rows": [
        "Input frames",
        (["1 frame ($R_0$)"], "r0"),
        *[([f"{k} frames"], f"frames{k}") for k in (2, 4, 8)],
        "Phase input and combined model",
        (["$R_0$ + phase"], "r0_phase"),
        (["$R_0$, 3 RSTBs"], "dpswin_rstb3"),
        (["Combined"], "combined"),
        (["Combined + phase"], "combined_phase"),
    ],
}

TABLES["size"] = {
    "caption": "Quality and computational cost for different sizes of the U-Net (filters of the first level), "
    "of the ResNet (filters $F$ of the first convolution, $4F$ in the 11 residual blocks) "
    "and of DPSWIN (feature channels $C$, residual Swin transformer blocks (RSTBs) of 4 layers).",
    "label_columns": ["Size"],
    "columns": ["rmse", "nmse", "lsd", "wlsd", "pd", "fp", "params", "flops", "time", "mem"],
    "rows": [
        "U-Net",
        (["21 filters"], "unet"),
        (["42 filters"], "unet_f42"),
        (["84 filters"], "unet_flops"),
        "ResNet",
        (["$F=16$"], "resnet"),
        (["$F=66$"], "resnet_flops"),
        "DPSWIN",
        (["$C=24$"], "dpswin_c24"),
        (["$C=48$"], "dpswin_c48"),
        (["$C=96$ ($R_0$)"], "r0"),
        (["$C=96$, 3 RSTBs"], "dpswin_rstb3"),
    ],
}

TABLES["factor4"] = {
    "caption": "Super-resolution factor 4 in range and Doppler (a quarter of the bandwidth and of the chirps) "
    "in comparison with factor 2. The non-learned baselines use the gain that compensates for the lower level of "
    "noise and clutter (zero-padded FFT and interpolation: gain 2 for factor 2, gain 4 for factor 4; "
    "$\\ell_1$ extrapolation: 1.11 and 1.74); for factor 4 also the other gains, as in "
    "Tab.~\\ref{tab:baselines} for factor 2. The best values are marked for each factor separately.",
    "label_columns": ["Method"],
    "columns": ["rmse", "nmse", "lsd", "wlsd", "offset", "iou3", "pd", "fp"],
    "best_per_section": True,
    "rows": [
        "Factor 2",
        (["Zero-padded FFT, gain 2"], "zpfft_g2"),
        (["Bicubic interpolation, gain 2"], "bicubic_g2"),
        (["Lanczos interpolation, gain 2"], "lanczos_g2"),
        ([r"$\ell_1$ extrapolation, gain 1.11"], "l1_g1.114"),
        (["U-Net"], "unet"),
        (["DPSWIN ($R_0$)"], "r0"),
        "Factor 4",
        (["Zero-padded FFT"], "zpfft_x4"),
        (["Zero-padded FFT, gain 4"], "zpfft_x4_g4"),
        (["Zero-padded FFT, gain 16"], "zpfft_x4_g16"),
        (["Bicubic interpolation"], "bicubic_x4"),
        (["Bicubic interpolation, gain 4"], "bicubic_x4_g4"),
        (["Bicubic interpolation, gain 16"], "bicubic_x4_g16"),
        (["Lanczos interpolation"], "lanczos_x4"),
        (["Lanczos interpolation, gain 4"], "lanczos_x4_g4"),
        (["Lanczos interpolation, gain 16"], "lanczos_x4_g16"),
        ([r"$\ell_1$ extrapolation"], "l1_x4"),
        ([r"$\ell_1$ extrapolation, gain 1.74"], "l1_x4_g1.743"),
        (["U-Net"], "unet_x4"),
        (["DPSWIN"], "r0_x4"),
    ],
}

# experiments of the tables with results per false-alarm rate and per environment
DETECTION_TABLE = [
    ("Zero-padded FFT, gain 2", "zpfft_g2"),
    (r"$\ell_1$ extrapolation", "l1"),
    ("U-Net", "unet"),
    ("U-Net, operations as $R_0$", "unet_flops"),
    ("ResNet, operations as $R_0$", "resnet_flops"),
    ("DPSWIN ($R_0$)", "r0"),
    ("$R_0$ + BCE CFAR loss", "cfar_bce_k1_l0.5"),
    ("$R_0$ + phase", "r0_phase"),
    ("Combined + phase", "combined_phase"),
]
ENVIRONMENT_TABLE = [
    ("Zero-padded FFT, gain 2", "zpfft_g2"),
    ("Bicubic interpolation, gain 2", "bicubic_g2"),
    (r"$\ell_1$ extrapolation, gain 1.11", "l1_g1.114"),
    ("U-Net", "unet"),
    ("U-Net, operations as $R_0$", "unet_flops"),
    ("DPSWIN ($R_0$)", "r0"),
    ("$R_0$ + phase", "r0_phase"),
]

# ======================================================================================================
# Figures with example maps, see scripts/make_figures.py
# ======================================================================================================
# Each panel is a tuple (title, name of the experiment, map), where map is 'super_res', 'high_res', 'low_res' (the
# input of the run), 'low_res_zero_padding' or 'low_res_no_zero_padding' (both inputs, see make_figures.load_maps).
# The figures show the first seed of the experiments. The non-learned baselines are shown with their gain
# (the panels share one color scale).

FIGURES = {}

FIGURES["inputs"] = [
    ("Low-res., no zero-padding", "zpfft", "low_res_no_zero_padding"),
    ("Low-res., zero-padding", "zpfft", "low_res_zero_padding"),
    ("High-res.", "zpfft", "high_res"),
]
FIGURES["baselines"] = [
    ("Zero-padded FFT", "zpfft_g2", "super_res"),
    ("Bicubic", "bicubic_g2", "super_res"),
    (r"$\ell_1$", "l1_g1.114", "super_res"),
    ("U-Net", "unet", "super_res"),
    ("U-Net, operations as $R_0$", "unet_flops", "super_res"),
    ("ResNet, operations as $R_0$", "resnet_flops", "super_res"),
    ("DPSWIN ($R_0$)", "r0", "super_res"),
    ("High-res.", "r0", "high_res"),
]
FIGURES["upsampling"] = [
    ("Pixel-shuffle", "dpswin_ps_w32", "super_res"),
    ("Zero-padding", "r0", "super_res"),
    ("High-res.", "r0", "high_res"),
]
FIGURES["compression"] = [
    ("Linear-scale", "lin_rmse_l1", "super_res"),
    ("Power-law", "pow_rmse", "super_res"),
    ("Log-scale ($R_0$)", "r0", "super_res"),
    ("High-res.", "r0", "high_res"),
]
FIGURES["frames"] = [
    ("1 frame ($R_0$)", "r0", "super_res"),
    ("2 frames", "frames2", "super_res"),
    ("4 frames", "frames4", "super_res"),
    ("8 frames", "frames8", "super_res"),
    ("High-res.", "r0", "high_res"),
]
FIGURES["combined"] = [
    ("DPSWIN ($R_0$)", "r0", "super_res"),
    ("$R_0$ + phase", "r0_phase", "super_res"),
    ("Combined + phase", "combined_phase", "super_res"),
    ("High-res.", "r0", "high_res"),
]
FIGURES["factor4"] = [
    ("Zero-padded FFT, factor 4", "zpfft_x4_g4", "super_res"),
    (r"$\ell_1$, factor 4", "l1_x4_g1.743", "super_res"),
    ("DPSWIN, factor 4", "r0_x4", "super_res"),
    ("DPSWIN, factor 2 ($R_0$)", "r0", "super_res"),
    ("High-res.", "r0", "high_res"),
]

# experiments whose detection rates are plotted over the SNR
DETECTION_FIGURE = [
    ("Zero-padded FFT", "zpfft_g2"),
    ("Bicubic", "bicubic_g2"),
    (r"$\ell_1$ extrapolation", "l1"),
    ("U-Net", "unet"),
    ("U-Net, operations as $R_0$", "unet_flops"),
    ("ResNet, operations as $R_0$", "resnet_flops"),
    ("2D SWIN, $W=8$", "swin2d_w8"),
    ("DPSWIN ($R_0$)", "r0"),
    ("$R_0$ + phase", "r0_phase"),
    ("Combined + phase", "combined_phase"),
]

# resolution test with injected point targets (scripts/run.sh --resolution, evaluation/resolution.py):
# the methods of the table and the figure for each super-resolution factor. The high-res. map and the
# zero-padded low-res. map (zero-padded FFT) are added from the results of the first run that has them.
RESOLUTION = {
    "resolution": [
        ("Bicubic", "bicubic_g2"),
        (r"$\ell_1$ extrapolation", "l1"),
        ("U-Net", "unet"),
        ("U-Net, operations as $R_0$", "unet_flops"),
        ("ResNet, operations as $R_0$", "resnet_flops"),
        ("2D SWIN, $W=8$", "swin2d_w8"),
        ("DPSWIN ($R_0$)", "r0"),
        ("$R_0$ + phase", "r0_phase"),
        ("Combined + phase", "combined_phase"),
    ],
    "resolution_x4": [
        ("Bicubic", "bicubic_x4_g4"),
        (r"$\ell_1$ extrapolation", "l1_x4"),
        ("U-Net", "unet_x4"),
        ("DPSWIN", "r0_x4"),
    ],
}
# experiments whose results contain the high-res. and the zero-padded low-res. map, for each factor
RESOLUTION_REFERENCE = {"resolution": "zpfft_g2", "resolution_x4": "zpfft_x4_g4"}

# experiments of the figure with quality over computational cost: one curve per model family
SIZE_FIGURE = {
    "U-Net": ["unet", "unet_f42", "unet_flops"],
    "ResNet": ["resnet", "resnet_flops"],
    "DPSWIN": ["dpswin_c24", "dpswin_c48", "r0", "dpswin_rstb3"],
}

# color of each method in all curve figures (Matplotlib colors), the same for both factors; the zero-padded FFT
# in the gray of the zero-padded low-res. map of the resolution figures. A family of the size figure takes the
# color of its last experiment that has one. Experiments without a color get unused colors of the cycle.
COLORS = {
    "zpfft_g2": "0.55",
    "bicubic_g2": "C5",
    "bicubic_x4_g4": "C5",
    "l1": "C3",
    "l1_x4": "C3",
    "unet": "C9",
    "unet_x4": "C9",
    "unet_flops": "C0",
    "resnet_flops": "C1",
    "swin2d_w8": "C4",
    "r0": "C2",
    "r0_x4": "C2",
    "r0_phase": "C6",
    "combined_phase": "k",
}


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "groups"
    if command == "groups":
        for group, names in GROUPS.items():
            num_runs = sum(len(_SEEDS[name]) for name in names)
            print(f"{group:15s} {num_runs:3d} runs: {' '.join(names)}")
        print(f"{'all':15s} {len(RUNS):3d} runs")
    elif command == "list":
        print("\n".join(select(sys.argv[2:] or ["all"])))
    elif command == "binds":
        for rid in select(sys.argv[2:]):
            print(f"{rid}:")
            for bind in RUNS[rid]:
                print(f"    {bind}")
    else:
        sys.exit(__doc__)
