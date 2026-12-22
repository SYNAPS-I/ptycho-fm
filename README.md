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

## Configuration API

`ptycho_fm.utils.config.load_config(path)` returns a Pydantic 2
`ptycho_fm.config.PtychoFMConfig`, with typed nested sections (for example,
`config.model.encoder.img_size`). The training alias `load_yaml_config` returns
the same model. Inheritance is merged before validation; unknown extension keys
are retained. YAML keys and CLI path overrides keep their existing meanings.

For dictionary consumers, YAML/JSON output, or checkpoint metadata, use
`config.model_dump(exclude_unset=True)`. Keeping unset fields excluded preserves
runtime defaults, including defaults that depend on the selected encoder or data
loader. Explicit `null` values are retained. Partial configs remain supported;
fields without a universal default use `None` until supplied or resolved by the
runtime. Assigning a section (e.g. `config.data = {...}`) validates it and marks it
for serialization; when editing a previously omitted section, assign that section
back before an `exclude_unset` dump.

Downstream integration: in `../ptychoFM-finetune/scripts/export_ptycho_fm.py`,
replace `load_config(config_path)["model"]` with
`load_config(config_path).model.model_dump(exclude_unset=True)`. The exporter's
remaining dictionary access and model constructor then work as before.
`inspect_ptycho_fm_inputs.py` reads JSON dictionaries and
`render_inference_test_plot.py` uses its own YAML loader; neither needs a change
for this API. Environments installing PtychoFM must include `pydantic>=2.0,<3`.

## Requirements

- Python >= 3.11
- PyTorch == 2.6.0
- NumPy >= 2.3.3
- h5py >= 3.15.0
- matplotlib >= 3.10.7
- torchinfo >= 1.8.0
- MLflow >= 3.0.0
- wandb >= 0.22.2

## Installation

Clone the repository to access the standalone scripts, cluster launchers, and
notebooks.

### Set up with uv

Install Git and uv for your operating system.
[Git installation guide](https://git-scm.com/install/) ·
[uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

Open a terminal and run `uv --version` to check that uv is available. For a
fresh checkout, run these commands from the folder where you want to keep the
project. If you already cloned the repository, open a terminal in that checkout.

```bash
git clone https://github.com/SYNAPS-I/ptycho-fm.git
cd ptycho-fm
```

From the repository root, create the project environment with Python 3.11.

```bash
uv sync --python 3.11
```

uv installs PtychoFM and its dependencies in `.venv`, an isolated Python
environment inside the checkout. It uses the dependency versions in `uv.lock`
and refreshes the file when needed. [uv guide to locking and syncing](https://docs.astral.sh/uv/concepts/projects/sync/)

Prefix the command-line examples in this README with `uv run` to use that
environment. These commands check the Python version and open the training
command's help.

```bash
uv run python --version
uv run ptycho-fm-train --help
```

To open the notebooks, launch JupyterLab with the optional plotting packages.

```bash
uv run --extra viz jupyter lab
```

### Install with pip

From the repository root, run this command in your Python environment.

```bash
pip install -e .
```

The project environment provides two console commands.

- `ptycho-fm-train --config config.yaml` — training entry point (equivalent to `python -m ptycho_fm.train`)
- `ptycho-fm-infer` — inference entry point (equivalent to `python -m ptycho_fm.inference`)

The distribution is named `ptycho-fm`; the Python import name is `ptycho_fm`.
Existing code should update imports from `ptycho_vit` to `ptycho_fm` and use
the new command names above. Import the model as
`from ptycho_fm.model.model import PtychoFM` (formerly `PtychoViT`).

The class rename preserves the architecture and parameter names. Existing
state-dict weights from the same architecture can be loaded for inference or
fine-tuning with the original model configuration. Training resumes from
`checkpoint_model.pth` plus `checkpoint.state`, which stores optimizer and
scheduler state, epoch, metrics, and per-rank random state. Keep the same optimizer
parameter groups when resuming. Whole-model pickle files created with
`torch.save(model, ...)` depend on the old class/module path and require
conversion to a state dict in an environment containing the original class.

## Data Format

The dataset expects paired HDF5 files in Ptychodus format.
[Ptychodus repository at the Advanced Photon Source](https://github.com/AdvancedPhotonSource/ptychodus)

- `*_dp.hdf5`: Contains diffraction patterns under key `'dp'` with shape `[N, H, W]`
- `*_para.hdf5`: Contains reconstruction parameters

**Required keys in `*_para.hdf5`:**
- `'object'`: Complex object array with shape `[1, H, W]`
  - Attributes: `'pixel_height_m'` (pixel size in meters)
- `'probe'`: Probe function (complex array)
- `'probe_position_x_m'`: Probe x-positions in meters with shape `[N]`
- `'probe_position_y_m'`: Probe y-positions in meters with shape `[N]`

**Directory structure:**
```
data/
├── object1_dp.hdf5
├── object1_para.hdf5
├── object2_dp.hdf5
├── object2_para.hdf5
└── ...
```

## Configuration

All training parameters are configured in `config.yaml`. The configuration uses a unified decoder structure to reduce redundancy.

Training also accepts optional path overrides:

```bash
ptycho-fm-train --config config.yaml \
  --data-path data/train \
  --test-path data/test/scan_dp.hdf5 \
  --finetune-from-model checkpoints/pretrained/best_model.pth \
  --model-save-path models
```

The same options work with `python -m ptycho_fm.train` and
`python ptycho_fm/train.py`. Underscore spellings such as `--data_path` are
also accepted. Each supplied option overrides the corresponding YAML value,
including values inherited through `extends`; omitted options keep the YAML settings.
Relative CLI paths are interpreted from the working directory, and `~` is expanded.

When `--data-path` is supplied, both `data.normalization_dict_path` and
`data.test_normalization` are set to `<data_path>/normalization.pkl` if it exists,
or to `null` if it is absent, overriding any configured values.
Training and test data use the same normalization file, even when `--test-path`
points to another directory. Without that file, unpacked training and test data
use `data.default_normalization`; packed data use their embedded normalization,
falling back to `data.default_normalization` for missing (NaN) values.
An existing invalid or unreadable file still raises an error. Without `--data-path`,
explicit normalization paths in YAML retain their existing behavior, including an
error for a missing file.

### Model Architecture

Training and inference use `PtychoFM`. Select its encoder via `encoder_type`:

```yaml
model:
  encoder_type: 'custom'  # Options: 'custom' (train from scratch), 'pretrained' (use pretrained encoder)
```

The model configuration has two main sections:
- `encoder`: Encoder-specific parameters (supports any image size)
- `decoder`: Decoder configuration (independent of encoder)

**Example - PtychoFM (256×256):**
```yaml
model:
  encoder_type: 'custom'
  encoder:
    img_size: 256
    patch_size: 16
    embed_dim: 512
    depth: 12
    num_heads: 8
    dropout: 0.1
    attn_dropout: 0.0
  decoder:
    base_channels: 64
    latent_dim: null      # null = auto-use encoder embed_dim
    num_stages: 4         # Number of upsampling stages (16×16 → 256×256)
    use_batchnorm: true
    dropout: 0.1
```

### Data Configuration

```yaml
data:
  data_path: data/train
  packed: false  # Auto-discover paired files

  scale: 10000.0
  normalization_dict_path: null  # Optional, e.g. data/train/normalization.pkl
  apply_noise: true        # Add synthetic noise to training and validation data
  test_apply_noise: false  # Add synthetic noise to test/inference data independently
  split_unit: object  # object (default) or pattern
  train_split: 0.95  # Fraction of the chosen split unit assigned to training
  random_seed: 8

  # DataLoader settings
  num_workers: 4
  prefetch_factor: 10
  pin_memory: true
  drop_last: false
  persistent_workers: false
```

Use `split_unit: object` for pre-training validation on unseen objects. All patterns
from an object stay together, and at least one object is required in each split.
For fine-tuning on a single scan, set `split_unit: pattern`; individual diffraction
patterns are randomly assigned to training and validation using `data.random_seed`.
This measures performance on held-out patterns within the scan, rather than on
unseen objects. Each split must contain at least one pattern, and each rank must
still receive at least one batch (a full batch when `drop_last: true`).

`data.subset_fraction`, when set, selects the first fraction of objects or patterns
according to `split_unit` before splitting. Complete-object validation plots are
skipped in pattern mode because its objects may also contain training patterns;
validation loss and separately configured test plots remain available.

### Training Configuration

```yaml
training:
  mode: 'unsupervised'  # 'supervised' or 'unsupervised'
  batch_size: 64
  learning_rate: 5.0e-4
  epochs: 201
  ngpus: 2
  loss_function: 'l1'  # Options: 'smooth_l1', 'mse', 'l1', 'poisson_nll'
  validation_plot_freq: 10
  validation_plot_num_objects: 1  # Complete held-out objects to stitch; null logs all
  validation_plot_object_crop: 180
  resume_from_checkpoint: false
```

Test and validation object plots stitch full patches using probe-power weights
(`|probe|²`, summed over incoherent modes of the first OPR component, matching
the forward model). Amplitude and phase are divided by accumulated illumination;
unilluminated pixels are zero. Legacy `test_plot_central_crop` and
`validation_plot_central_crop` settings warn and are ignored. Final object-border
cropping remains controlled by the object-crop settings.

`scripts/run_inference_and_stitch.py` uses the same weighting for paired
`*_dp.hdf5` / `*_para.hdf5` inputs. Its legacy `--central-crop` option is also
ignored with a warning.

## Model Architecture Details

1. **ViT Encoder**: Processes images at the configured resolution (`img_size` and `patch_size`)
   - Example 256×256: 16×16 patches with patch_size=16 → 16×16 feature map
   - Example 512×512: 32×32 patches with patch_size=16 → 32×32 feature map
   - Supports both custom (train from scratch) and pretrained encoders
2. **CNN Decoders**: Two symmetric decoders (amplitude/phase) with configurable stages
   - Set `num_stages` to match the required upsampling from the encoder output
3. **Physics Forward Model**: Enforces ptychographic physics

### Physics Integration

PtychoFM enforces ptychographic physics:
```python
# Subtract probe intensity contribution
x = x - sqrt(probe_intensity)

# Encode to latent representation
latent = encoder(x)

# Decode to amplitude and phase
amp = amp_decoder(latent)      # sigmoid activation
phase = ph_decoder(latent)     # tanh activation, scaled to [-π, π]

# Apply physics forward model
complex_object = amp * exp(i * phase)
Psi = FFT(complex_object * probe)
predicted_diffraction = |Psi|²
```

## Usage

### Single-GPU Training

Run from the repository root to use its `config.yaml`:

```bash
ptycho-fm-train --config config.yaml
# equivalent:
python -m ptycho_fm.train --config config.yaml
```

### Multi-GPU Training with DDP

```bash
torchrun --nnodes 1 --nproc-per-node 2 -m ptycho_fm.train --config config.yaml
```

### Inference

```bash
ptycho-fm-infer --config config.yaml \
  --test-path data/test/scan_dp.hdf5 \
  --checkpoint checkpoints/best_model.pth \
  --output-dir results/inference
```

Inference saves per-pattern arrays named for the input scan. Use
`--normalization-file` to supply a separate normalization map. If the config
specifies a saved run under `paths.model_save_path` and `trainer.run_name`,
inference can load that run's `best_model.pth` when `--checkpoint` is omitted.
In that case, the default output directory includes the run name.
The same options work with `python -m ptycho_fm.inference`.

## Iterative Phase Retrieval

The reconstruction scripts use Pty-Chi, the PyTorch-based ptychography package
developed by Du et al.
[Advanced Photon Source GitHub repository](https://github.com/AdvancedPhotonSource/pty-chi) ·
[Du et al., *Pty-Chi: A PyTorch-based modern ptychographic data analysis package* (2025)](https://arxiv.org/abs/2510.20929)

`ptychi_recon.py` reconstructs the complex object and probe from diffraction
frames, an initial probe, and scan positions. It supports LSQML, ePIE, rPIE,
difference map (DM), and RAAR. It saves diffraction patterns and reconstruction
snapshots as HDF5 files and writes a loss history as CSV.

Copy the [example YAML config](scripts/iterative_reconstruction/recon_config.yaml)
to `recon_config.yaml` in the repository root and edit it for your data.

- In `mode: range`, set `data_root`, `scan_start`, and `scan_end`. Supply
  `probe_template` and `positions_template` to find the inputs for each scan.
- In `mode: watch`, replace the range options with the commented watch options.
  Set `watch_dir` to monitor for new HDF5 files and supply `probe_path` and
  `positions_path` for the shared inputs.

In either mode, set `engine`, the detector `crop`, the object `pixel_size` in
meters, and `output_dir`. Preview the jobs from the repository root, then rerun
without `--dry-run` to start reconstruction.

```bash
uv run python scripts/iterative_reconstruction/recon_dispatch.py --config recon_config.yaml --dry-run
```

## Data Loading

### PtychographyDataset
- Loads probe positions from HDF5 file in meters
- Converts positions to pixels using `pixel_height_m` attribute
- Extracts patches using Fourier shift for sub-pixel accuracy
- Applies Poisson noise to diffraction patterns (optional)
- Efficient caching of object and probe data

### CombinedDataset
- Auto-discovers paired HDF5 files in directory
- Manages multiple `PtychographyDataset` instances
- Provides unified indexing across all files
- Works seamlessly with PyTorch `DataLoader` and `DistributedSampler`

### Normalization
- Per-object normalization factors loaded from pickle file
- Format: `{object_name: normalization_factor}`
- Falls back to default value if object not found

## Training Details

### Distributed Training
- PyTorch DDP for efficient multi-GPU training
- `DistributedSampler` automatically partitions data across GPUs
- Only rank 0 logs to WandB and saves checkpoints
- Gradient synchronization across all processes

### Checkpointing
Checkpoints include:
- Model state dict
- Optimizer state dict
- Epoch number
- Training/validation losses
- Model configuration

Resume training by setting `resume_from_checkpoint: true` in config.

## Iteration and isoFLOP training

See [iteration training and isoFLOP analysis](docs/iter_flops.md) for configuration inheritance, compute accounting, exact mid-epoch resume, cooldown, sweep/plot commands, and historical Figure 4 conventions. Epoch training remains the default.

## Experiment Tracking

Training supports either Weights & Biases or MLflow. Enable exactly one backend
and comment out the unused backend's complete configuration block. The shared
`tracking` section controls parameter, scalar metric, artifact, system metric,
and per-batch logging identically for both backends.

```yaml
trainer:
  # null creates YYYYMMDD-HHMMSS for a fresh run; set the saved name to resume
  run_name: null

tracking:
  dataset_name: 'dataset-description'
  notes: 'Experiment notes'
  log_parameters: true
  log_metrics: true
  log_artifacts: true
  log_system_metrics: true
  log_every_n_batches: 50  # Set to null to disable batch metrics

wandb:
  enabled: true
  entity: 'your-entity'
  project: 'ptycho-fm'

# mlflow:
#   enabled: true
#   tracking_uri: 'http://127.0.0.1:5000'  # Or set MLFLOW_TRACKING_URI
#   experiment_name: 'ptycho-fm'
#   tags: {}
#   azureml_compat: false  # Enable only for Azure ML registry endpoints
```

The resolved `trainer.run_name` is shared by the local `run<name>` directory,
MLflow, and W&B. On `resume_from_checkpoint: true`, set `run_name` to the
existing timestamp; the tracker run is looked up by that name, so no tracker ID
is required. Run names must be unique within the selected tracker experiment or
project.

For epoch-only tracking, set `tracking.log_every_n_batches: null` and leave
`training.log_every: 0` and `training.log_at_flops: []`. Training and validation
metrics are then emitted after each completed epoch. Set `training.log_every` to
a positive iteration interval, or populate `training.log_at_flops`, to enable
the iteration/FLOP validation and logging path instead. All scalar metric steps
refer to completed iterations.

Setting `tracking_uri` configures the MLflow client; it does not start a
tracking server. Start the repository's local server launcher with:

```bash
./scripts/start_mlflow_server.sh
```

The host and port defaults are editable near the top of the script. They can
also be overridden for one run, for example:

```bash
MLFLOW_SERVER_HOST=0.0.0.0 MLFLOW_SERVER_PORT=5001 ./scripts/start_mlflow_server.sh
```

`127.0.0.1` permits local clients only; `0.0.0.0` accepts connections on all
interfaces and should be protected by appropriate firewall and authentication
controls. Alternatively, point `tracking_uri` at an existing accessible
server. The Azure ML registry compatibility workaround is disabled by default
and should be enabled only for an Azure ML endpoint.

Both backends receive the same flattened run parameters, metric names, batch
cadence, global iteration step, configuration artifact, and validation/test
plots. Backend-native presentation still differs:

| Capability | W&B | MLflow |
| --- | --- | --- |
| Plots | Interactive media entries | Files under `val_plots/` and `test_plots/` |
| Configuration | Versioned W&B artifact | File under the `config/` artifact path |
| System metrics | W&B system monitor | MLflow system-metrics collector |
| Resume tracking run | Lookup by `trainer.run_name` | Lookup by `trainer.run_name` |
| Model registry | Not wired | Available in `MLflowLogger`, but not called by training |


## Testing

Run tests to verify functionality (after `pip install -e .`):

```bash
pytest tests/
```

## Development

### Code Organization
- **ptycho_fm/model/model.py**: ViT-based model (PtychoFM - unified, supports any image size)
- **ptycho_fm/model/decoders.py**: CNN decoders used by PtychoFM
- **ptychi.image_proc**: Fourier-shift patch extraction and placement from the ptychi dependency
- **ptycho_fm/utils/math.py**: Coordinate transforms and scan-position utilities
- **ptycho_fm/data.py**: Dataset classes for loading Ptychodus format files
- **ptycho_fm/training.py**: Training and validation logic

### Adding New Models
1. Define model class in `ptycho_fm/model/model.py`
2. Add config section in `config.yaml` under `model:`
3. Update model selection logic in `ptycho_fm/train.py`

## License

This project is under development at the Advanced Photon Source, Argonne National Laboratory.
