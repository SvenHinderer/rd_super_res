# Super-Resolution of Range-Doppler Maps

Code for the paper

> S. Hinderer, J. Riese, Z. Yin, B. Yang, "Super-Resolution of Range-Doppler Maps: A Case Study with
> Chirp-Sequence Radar and Transformer", [arXiv:2608.27354](https://arxiv.org/abs/2608.27354), 2026.

**DPSWIN** reconstructs high-resolution range-Doppler maps using separate attention windows
along range and velocity. We compare it with 2D SWIN, U-Net, ResNet, a zero-padded FFT,
interpolation and ℓ1 extrapolation.

Each radar frame contains 64 chirps of 512 samples. We keep the central `64/f` chirps and
`512/f` samples per chirp. This reduces range and velocity resolution by a factor of 2 (default)
or 4 while preserving the maximum range and velocity.

## Requirements

Linux, Python 3.9 and an NVIDIA GPU with TensorFlow 2.19 and Keras 2. Tests run on CPU.
SLURM is optional.

## Installation

```bash
conda create -n rd_upsampling python=3.9 && conda activate rd_upsampling
# or without conda: python3.9 -m venv ~/rd_upsampling && source ~/rd_upsampling/bin/activate
pip install -r requirements.lock      # exact versions of all packages (requirements.txt: direct dependencies only)
```

Run commands from the repository root. The [shell scripts](scripts/env.sh) activate the
environment automatically. For Python commands, activate it first.

## Setup

1.  Check the installation without downloading any data.

        python -m unittest discover -s tests -t . -v

2.  Download the [dataset](dataset_release/README.md) from Zenodo (DOI `10.5281/zenodo.25162236`,
    about 5 GB) and unpack it into `dataset/<location>/<recording>.npy`. To change the default
    directories (`dataset/`, `tfrecords/`, `runs/`), edit [configs/paths.gin](configs/paths.gin).

3.  Create the TFRecords (about 1.8 GB). The output directory must not already exist.

        python main.py --create_tfrecords

Each example contains eight low-resolution frames and the last frame at full resolution.
The split by recording location gives
3,109 training, 723 validation and 811 test examples. Different zones of one site can appear
in different splits.

## Running the experiments

**Quick check.** Dummy runs use small models, a data subset and two training epochs.
Start with three runs or test the full pipeline locally (1–2 hours on one GPU).

```bash
scripts/run.sh --local --dummy r0_s1 zpfft_s1 l1_s1

# Full dummy pipeline
scripts/run.sh --local --dummy all
scripts/run.sh --local --dummy --resolution core factor4 l1 l1_x4 resnet_flops combined
scripts/make_paper.sh --dummy
```

**Full experiments.** By default, `run.sh` submits SLURM jobs. Add `--local` to run on this machine, one run after another.

```bash
scripts/run.sh all
scripts/status.sh

# After training and evaluation finish
scripts/run.sh --resolution core factor4 l1 l1_x4 resnet_flops combined

# After the resolution jobs finish
scripts/make_paper.sh
```

- **SLURM** runs up to four jobs at once (`--parallel N`). Adjust [job resources](scripts/slurm_job.sh)
  for your cluster (1 GPU, 32 GB, 90 hours per job). Add its partition, QOS or account there or set
  `SBATCH_PARTITION`, `SBATCH_QOS`, `SBATCH_ACCOUNT`. Logs go to `logs/`.
- **Resume** by repeating the command. Completed runs are skipped, training resumes from the last
  checkpoint and interrupted evaluations restart. Wait for pending and active jobs before
  resubmitting. Pending jobs load the code when they start. To train a run again, delete its directory.
- **`--eval-only`** repeats evaluation, including timing. Compare timings on the same GPU type.
- **`--resolution`** tests single-frame models with injected targets. It leaves other results intact.
- **Dummy runs** are stored in `runs_dummy/`. Completed runs there are skipped too, so delete runs
  that were created with other code or on another machine.

### Training and checkpoint selection

Networks train for 400 epochs. Evaluation uses the checkpoint with the lowest **validation loss**
(`checkpoint_best`). Training resumes from `checkpoint_latest`. Test scores in `history.csv`
are used only for plots.

In `scripts/status.sh`, `best` tracks the lowest validation **LSD** so runs with different losses
can be compared. This epoch can differ from the selected checkpoint. `OVERFIT` flags a rise
of more than 2% from the minimum LSD to the latest value.

## Experiments

The [default configuration](configs/config.gin) defines **R0**, a DPSWIN model with 64-bin windows,
96 channels and RMSE loss. It takes the log10 magnitudes of one zero-padded frame.
[experiments.py](experiments.py) defines the variants, tables and figures.

| Group | Runs | Content |
|---|---|---|
| `core` | 29 | FFT and interpolation baselines, U-Net, R0 and 2D SWIN |
| `resnet` | 10 | ResNet matched to R0 by parameter or operation count |
| `windows` | 16 | Window sizes, zero-padding and pixel shuffle |
| `shift` | 3 | DPSWIN without window shifts |
| `cfar`, `cfar_variants`, `cfar_balance` | 14, 4, 3 | CFAR losses, thresholds and class weights |
| `wlsd` | 6 | Weighted LSD loss |
| `compression` | 7 | Linear and power-law magnitudes |
| `factor4` | 11 | FFT, interpolation, U-Net and DPSWIN at factor 4 |
| `classical` | 4 | ℓ1 extrapolation at both factors, with and without gain correction |
| `size` | 4 | U-Net and DPSWIN variants with different widths or depths |
| `frames` | 3 | 2, 4 or 8 input frames |
| `combined` | 3 | Phase inputs, larger windows and combined losses |

No results are available for `swin2d_w64`. Training requires about 23 GB per example.

Pass a group, experiment or run ID (`<experiment>_s<seed>`) to `scripts/run.sh`.

```bash
python experiments.py groups          # List groups and experiments
python experiments.py list core       # List run IDs in a group
python experiments.py binds r0_s1     # Inspect a run's settings
python main.py --run_name my_test --gin_bind "SwinIR.window_size = 32"
```

## Outputs

Each run stores its settings, logs, history and checkpoints in `runs/<run>/`
(`runs_dummy/<run>/` for dummy runs). Evaluation writes these files to `results/`.

| File | Content |
|---|---|
| `metrics.json` | mean of all metrics over the test set, evaluated checkpoint and its epoch |
| `per_example.csv` | all metrics for each test example, with location and environment |
| `detection.json` | detection-oriented evaluation |
| `cost.json` | parameters, operations, inference time and peak memory, device |
| `examples.npz` | input, output and high-resolution maps of 24 test examples (for the figures) |
| `resolution.json`, `resolution_examples.npz` | resolution test (`--resolution`) |

`scripts/make_paper.sh` writes tables and figures to `paper/` or `paper_dummy/`.
The paper uses a selection of these results.

- `tables/` contains LaTeX and CSV tables with means and standard deviations across seeds.
  `comparison_to_r0.csv` reports paired differences from R0 (`r0_x4` for factor 4)
  with block-bootstrap confidence intervals.
- `figures/` contains individual PDFs. In the map folders, `info.json` supplies the panel titles.

| Folder | Figures |
|---|---|
| `examples/<figure>/<index>/` | maps of a test example for each figure of `experiments.FIGURES` and the differences to the high-res. map |
| `runs/<run>/<index>/` | both inputs (with and without zero-padding), output, high-res. map and differences of every run |
| `representations/<index>/` | the input of R0 as \|X\|^γ (γ = 2, 1, 0.5, 0.3, 0.1) and log10 \|X\| |
| `cfar_masks/` | high-res. map and soft and hard CA-CFAR masks |
| `detection/`, `size/` | detection rate and false peaks over the SNR; LSD, detection rate and false peaks over the operations |
| `resolution/<name>/`, `resolution_maps/<name>/` | probability of resolution over the separation; maps of injected targets (default 20 dB, configurable via `--map_snr`) |
| `training/` | training curves of each run and of all runs |

Set figure dimensions in inches and font size in points. Map widths include the colorbar.

```bash
python scripts/make_figures.py --only examples representations cfar --map_size 2.0 1.7 --font_size 8
python scripts/make_figures.py --only detection resolution size --curve_size 1.6 1.5 --font_size 8
```

## Your own recordings

Use a `.npy` recording with the same radar settings and shape `(frames, 64, 512)`.
The script applies the test pipeline to the last frame by default (`--frame`), prints RMSE,
NMSE and LSD, and saves one comparison PDF per recording in `recordings/` (`--out DIR`).

```bash
python scripts/show_recording.py --run_name zpfft_g2_s1 unet_s1 r0_s1 my_recordings/test123.npy
python scripts/show_recording.py --run_name r0_s1 my_recordings/ --no_show
```

## Data, metrics and evaluation

We subtract each chirp's mean, apply Hamming windows and compute the range and Doppler FFTs.
Low-resolution frames can be zero-padded to the high-resolution grid. We discard the DC range bin.

The network sees the full map. To exclude antenna coupling, losses and metrics start at range bin 6
(22.5 cm, `min_range_m = 0.22`). Figures shade the first five bins in gray.

**Reconstruction.** We compute each metric per example, then average over the test set.
Here `a` and `b` are the reference and predicted magnitudes. Logarithms use a floor of `1e-12`.

| Metric | Definition |
|---|---|
| `rmse_lin` | `sqrt(mean((a - b)^2))` |
| `nmse_db` | `10 log10(mean((a - b)^2) / mean(a^2))` |
| `lsd` | `sqrt(mean(d^2))`, where `d = log10(a) - log10(b)` |
| `wlsd` | `sqrt(mean(((a + b) / 2)^0.3 * d^2))` |
| `level_offset_db` | `mean(20 log10(b / a))` |
| `iou_pfa_1e-2`, `iou_pfa_1e-3` | Intersection over union of CA-CFAR detections at each false-alarm rate |

**[Detection](evaluation/detection.py).** We use high-resolution CA-CFAR peaks as the reference
and report detection and false-peak rates by SNR. We also measure false alarms in a target-free region.

**[Resolution](evaluation/resolution.py).** We inject point targets at known positions into 400 test
frames. For one target, we measure peak width and localization error. For two, we measure the
probability of resolving both peaks as a function of range or velocity separation.

**[Cost](evaluation/cost.py).** We report parameter count, operations per forward pass, inference time
and peak GPU memory. One multiply-accumulate counts as two operations.

## Baselines

- **Zero-padded FFT, bicubic and Lanczos-3 interpolation.** For upsampling factor `f`, we test gains
  of `1`, `f` and `f²`. The latter two compensate for the lower FFT magnitudes of noise and isolated
  targets, respectively. Gain does not affect CA-CFAR detections.
- **[ℓ1 extrapolation](models/classical.py).** FISTA fits a sparse set of 2D complex exponentials
  to estimate missing samples and chirps. The recorded samples stay unchanged. Only they carry noise,
  so the method is also evaluated with the gain 1.114 (factor 4: 1.743), which brings the noise to the
  high-resolution level.
- **[U-Net](models/baselines.py) and [ResNet](models/resnet.py).** We compare two sizes of each model.
  One approximates R0's parameter count and the other its operation count.

## Code

- [Training](train.py) and [evaluation](evaluation/evaluation.py) start in [main.py](main.py).
- [Data processing](utils/) converts recordings to TFRecords and computes range-Doppler maps.
- [Models](models/), [losses](losses.py) and [CA-CFAR](cfar.py) use [Gin settings](configs/).

When importing modules in your own scripts, set `TF_USE_LEGACY_KERAS=1` before importing
TensorFlow. Fixed seeds control initialization, dropout and shuffling, but GPU results can vary.

Windows that cover a whole axis are not shifted along it (DPSWIN with W = 64: only the range
windows are shifted; W = 256: none).

## Citation

If you use this code, please cite the paper. If you use the dataset, please cite the paper and the dataset:

```bibtex
@article{hinderer2026superresolution,
  title   = {Super-Resolution of Range-{D}oppler Maps: A Case Study with Chirp-Sequence Radar and Transformer},
  author  = {Hinderer, Sven and Riese, Jonathan and Yin, Zheming and Yang, Bin},
  journal = {arXiv preprint arXiv:2608.27354},
  year    = {2026}
}

@misc{hinderer2026dataset,
  title     = {60 {GHz} Chirp-Sequence Radar Dataset for Range-{D}oppler Super-Resolution in Pedestrian Environments},
  author    = {Hinderer, Sven and Riese, Jonathan and Yin, Zheming and Yang, Bin},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.25162236}
}
```

## License

The code is released under the MIT License ([LICENSE](LICENSE)). Two files contain code of projects under the
Apache License 2.0 ([models/LICENSE-Apache-2.0.txt](models/LICENSE-Apache-2.0.txt)), see their headers:
`models/swinir_tensorflow.py` is a modified TensorFlow port of the official
[SwinIR](https://github.com/JingyunLiang/SwinIR) implementation, with Swin transformer layers based on the Keras
example [Image classification with Swin Transformers](https://keras.io/examples/vision/swin_transformers/), and
`models/stochastic_depth.py` (drop path) is adapted from the TensorFlow Model Garden. The dataset is published
separately under CC BY 4.0.
