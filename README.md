# ptycho-fm

Physics-aware Vision Transformer with CNN Decoders for Ptychography Reconstruction

## Overview

This project implements **PtychoFM**, a Vision Transformer encoder with CNN decoders for ptychographic image reconstruction. It supports custom and pretrained encoders and combines learned representations with physics-based constraints to reconstruct amplitude and phase information from diffraction patterns.

## Key Features

- **Encoder options**: Custom or pretrained Vision Transformer with CNN decoders
- **Physics-aware** — Uses the ptychographic forward model for training in diffraction space
- **Distributed training**: PyTorch DDP (DistributedDataParallel) for multi-GPU training
- **Flexible configuration**: YAML-based config with unified decoder specification
- **Multi-dataset support**: Automatic discovery and loading of HDF5 file pairs
- **Multiple loss functions**: SmoothL1, MSE, L1, and PoissonNLL
- **Training modes**: Supervised (amp/phase loss) or unsupervised (diffraction loss)
- **Experiment tracking**: Integrated Weights & Biases logging

## Project Structure

```
ptycho-fm/
├── ptycho_fm/                     # Installable package (import ptycho_fm)
│   ├── __init__.py
│   ├── train.py                   # Training entry point (ptycho-fm-train)
│   ├── inference.py               # Inference entry point (ptycho-fm-infer)
│   ├── training.py                # Trainer class with train/validation loops
│   ├── data.py                    # PtychographyDataset, CombinedDataset, RankShardedSubset
│   ├── data_simple_pack.py        # Packed-HDF5 dataset (PtychographyDatasetPacked)
│   ├── custom_loss.py             # Custom loss functions (WeightedLoss)
│   ├── prefetcher.py              # CUDAPrefetcher
│   ├── model/
│   │   ├── model.py               # PtychoFM (unified ViT-based model)
│   │   ├── vit.py                 # Custom ViT encoder
│   │   ├── vit_pretrained.py      # Pretrained ViT encoder
│   │   └── decoders.py            # Decoder256
│   └── utils/
│       ├── math.py                # Coordinate transforms and scan positions
│       └── utils.py               # compute_sha256, misc
├── tests/                         # Tests (not shipped in the wheel)
├── scripts/                       # Standalone CLIs / HPC helpers (not shipped in the wheel)
├── hpc_submission_scripts/        # Cluster submission wrappers
├── docker/                        # Container build
├── configs/                       # Per-cluster configs
├── config.yaml                    # Default training config
└── pyproject.toml                 # Package + dependencies
```

## Installation

Install [Git](https://git-scm.com/install/) and
[uv](https://docs.astral.sh/uv/getting-started/installation/). Clone the review
branch to get the manuscript notebooks and standalone scripts.

```bash
git clone --branch review/ptychofm-v1 --single-branch https://github.com/SYNAPS-I/ptycho-fm.git
cd ptycho-fm
uv sync --python 3.11 --extra viz
```

This creates a local Python environment in `.venv` using the versions in
`uv.lock`.

## Manuscript figures

Place the supplied data and prediction files in the checkout, preserving their
`data/` and `results/` paths. Launch JupyterLab from the repository root.

```bash
uv run --extra viz jupyter lab
```

Open the relevant notebook in [`notebooks/manuscript/`](notebooks/manuscript/)
and run the cells in order. The README files supplied with the reconstruction
data identify the inputs for each figure.

## S26 fly-scan inference

Place the supplied models under `models/`. From the repository root, run
the Figure 2 scan with the 43M checkpoint. The resolution scan uses this same checkpoint.

```bash
uv run python scripts/s26/run_flyscan_inference.py \
  data/reconstructions/fig2/flyscan/flyscan_dp.hdf5 \
  --config models/cmos/43M/config.yaml \
  --checkpoint models/cmos/43M/checkpoint_model.pth \
  --output-dir results/inference/reproduced_fig2
```

The script reads the full 256 × 256 frames from `dp` and uses the maximum
diffraction intensity in the scan for normalization. It saves `pred_amp.npy`
and `pred_ph.npy` in the output directory. If you run out of memory, try a smaller batch size by adding --batch-size 64. The default batch size is 256.

The default grid is 201 × 200 in zigzag order with a 14-pixel step. Noise is off by default.

The Josephson junction data (Fig. 4) were collected during a different
beamtime. Use the `config.yaml` and `checkpoint_model.pth` in
`models/josephson_junction/finetune1/` and add `--ny 200` to the command.

### Apple Silicon

Check whether PyTorch can use your Mac's GPU.

```bash
uv run python -c "import torch; print(torch.backends.mps.is_available())"
```

If it prints `True`, add `--device mps` to the S26 inference command. If
MPS runs out of memory, try a smaller batch such as `--batch-size 8`.
Use `--device cpu` if MPS is unavailable or an operation is unsupported.
[PyTorch MPS guide](https://docs.pytorch.org/docs/2.6/notes/mps.html)

If you have neither a CUDA-capable NVIDIA GPU nor an Apple Silicon Mac,
add `--device cpu` to the S26 inference command.

## Data Format

The dataset uses paired HDF5 files in the
[Ptychodus format](https://github.com/AdvancedPhotonSource/ptychodus) from the
Advanced Photon Source. The `*_dp.hdf5` file holds the diffraction frames in
`dp`. The matching `*_para.hdf5` file holds the complex object, probe, and scan
positions.

## Iterative Phase Retrieval

The iterative reconstruction script uses [Pty-Chi](https://github.com/AdvancedPhotonSource/pty-chi)
to recover the complex object and probe from diffraction frames, an initial
probe, and scan positions. It saves reconstruction snapshots as HDF5 and a loss
history as CSV. See [Du et al. (2025)](https://arxiv.org/abs/2510.20929) for the
reconstruction methods.

Copy the [example config](scripts/iterative_reconstruction/recon_config.yaml)
to `recon_config.yaml` and set the input paths, scan range, reconstruction
engine, and output directory. Preview the jobs from the repository root, then
remove `--dry-run` to run them.

```bash
uv run python scripts/iterative_reconstruction/recon_dispatch.py --config recon_config.yaml --dry-run
```

## License

This project is under development at the Advanced Photon Source, Argonne National Laboratory.
