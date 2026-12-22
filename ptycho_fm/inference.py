import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ptycho_fm.data import PtychographyDataset
from ptycho_fm.utils.config import load_config, run_directory
from ptycho_fm.utils.inference import load_checkpoint, resolve_inference_model


def main() -> None:
    """Entry point for `ptycho-fm-infer` and `python -m ptycho_fm.inference`."""
    parser = argparse.ArgumentParser(description="Save per-pattern PtychoFM predictions.")
    parser.add_argument("--config", default="config.yaml", help="Model YAML configuration")
    parser.add_argument("--test-path", help="Paired HDF5 scan (defaults to data.test_path)")
    parser.add_argument(
        "--checkpoint", type=Path,
        help="Model weights (defaults to the configured run's best_model.pth)",
    )
    parser.add_argument("--normalization-file", help="Override data.test_normalization")
    parser.add_argument("--output-dir", type=Path, help="Destination (defaults to results/inference)")
    args = parser.parse_args()

    config = load_config(args.config)
    data = config.data.model_dump(exclude_unset=True)
    test_data_path = args.test_path or data.get("test_path")
    if not test_data_path:
        parser.error("set --test-path or data.test_path in the YAML configuration")

    checkpoint = args.checkpoint
    default_output_dir = Path("results/inference")
    if checkpoint is None:
        try:
            run_path = run_directory(config)
        except (TypeError, ValueError) as error:
            parser.error(f"set --checkpoint or configure a saved run: {error}")
        checkpoint = run_path / "best_model.pth"
        default_output_dir /= run_path.name

    # Create test dataset
    normalization_path = args.normalization_file or data.get('test_normalization')
    test_dataset = PtychographyDataset(
        os.path.expanduser(test_data_path),
        data.get('scale', 10000.0),
        os.path.expanduser(normalization_path) if normalization_path is not None else None,
        default_normalization=data.get('default_normalization', 100000.0),
        apply_noise=data.get('test_apply_noise', False),
        cache_object=data.get('cache_object', True),
        cache_memory_budget_mb=data.get('cache_memory_budget_mb', 512),
        max_probe_modes=data.get('max_probe_modes', 8),
        max_OPR_modes=data.get('max_OPR_modes', 1),
        object_name=data.get('test_dataset_object_name'),
    )

    BATCH_SIZE = 256
    dataloader_kwargs = {
        'batch_size': BATCH_SIZE,
        'num_workers': 0,  # Must be 0 for inference with memory-mapped arrays to avoid bus errors
        'pin_memory': False,  # Disable pin_memory to reduce memory pressure
    }

    # Note: num_workers is forced to 0 for inference because memory-mapped arrays
    # created in the main process cannot be safely accessed from DataLoader worker processes

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **dataloader_kwargs
    )

    # Load model
    print('Loading model')
    model_config = config.model.model_dump(exclude_unset=True)
    model_config.setdefault("encoder", {}).setdefault("img_size", config.model.encoder.img_size)
    model, img_size = resolve_inference_model({"model": model_config}, predict_diffraction=True)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Clear any cached memory before loading model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f'GPU memory before loading model: {torch.cuda.memory_allocated()/1024**3:.2f} GiB allocated, {torch.cuda.memory_reserved()/1024**3:.2f} GiB reserved')

    load_checkpoint(model, checkpoint.expanduser(), DEVICE)
    print('Model loaded successfully')

    if torch.cuda.is_available():
        print(f'GPU memory after loading model: {torch.cuda.memory_allocated()/1024**3:.2f} GiB allocated, {torch.cuda.memory_reserved()/1024**3:.2f} GiB reserved')

    # Make predictions and save directly to disk
    def predict_and_save(model, dataloader, output_dir, prefix, img_size, device=DEVICE):
        """Run inference and save results directly to disk using memory-mapped arrays.

        This avoids loading the entire dataset into RAM.

        Args:
            model: The model to use for inference
            dataloader: DataLoader for the dataset
            output_dir: Directory to save results
            prefix: Prefix for output files (e.g., 'train' or 'val')
            device: Device to run inference on
        """
        # Get dataset size and image dimensions
        total_samples = len(dataloader.dataset)

        print(f'Creating memory-mapped arrays for {total_samples} samples...')

        # Create memory-mapped arrays that write directly to disk
        pred_diff = np.lib.format.open_memmap(
            os.path.join(output_dir, f'pred_diff_{prefix}.npy'),
            mode='w+', dtype=np.float32, shape=(total_samples, img_size, img_size)
        )
        pred_amp = np.lib.format.open_memmap(
            os.path.join(output_dir, f'pred_amp_{prefix}.npy'),
            mode='w+', dtype=np.float32, shape=(total_samples, img_size, img_size)
        )
        pred_ph = np.lib.format.open_memmap(
            os.path.join(output_dir, f'pred_ph_{prefix}.npy'),
            mode='w+', dtype=np.float32, shape=(total_samples, img_size, img_size)
        )
        gt_diff = np.lib.format.open_memmap(
            os.path.join(output_dir, f'gt_diff_{prefix}.npy'),
            mode='w+', dtype=np.float32, shape=(total_samples, img_size, img_size)
        )
        gt_amp = np.lib.format.open_memmap(
            os.path.join(output_dir, f'gt_amp_{prefix}.npy'),
            mode='w+', dtype=np.float32, shape=(total_samples, img_size, img_size)
        )
        gt_ph = np.lib.format.open_memmap(
            os.path.join(output_dir, f'gt_ph_{prefix}.npy'),
            mode='w+', dtype=np.float32, shape=(total_samples, img_size, img_size)
        )

        model.to(device)
        model.eval()

        sample_idx = 0
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                diff_amp, amp_patch, ph_patch, probe, _probe_pos, norm, scale = batch

                batch_size = diff_amp.size(0)  # Actual batch size (may be smaller for last batch)

                input_diff = diff_amp.to(device)
                input_probe = torch.view_as_real(probe.clone().detach()).to(device)
                input_norm = norm.to(device)
                input_scale = scale.to(device)

                output_diff, output_amp, output_ph = model(input_diff, input_probe, input_norm, input_scale)

                # Write directly to memory-mapped arrays (which write to disk)
                pred_diff[sample_idx:sample_idx+batch_size] = output_diff.squeeze().detach().cpu().numpy()
                pred_amp[sample_idx:sample_idx+batch_size] = output_amp.squeeze().detach().cpu().numpy()
                pred_ph[sample_idx:sample_idx+batch_size] = output_ph.squeeze().detach().cpu().numpy()
                gt_diff[sample_idx:sample_idx+batch_size] = input_diff.squeeze().detach().cpu().numpy()
                gt_amp[sample_idx:sample_idx+batch_size] = amp_patch.squeeze().detach().numpy()
                gt_ph[sample_idx:sample_idx+batch_size] = ph_patch.squeeze().detach().numpy()

                # Explicitly delete tensors and clear cache to prevent memory buildup
                del input_diff, input_probe, input_norm, input_scale
                del output_diff, output_amp, output_ph
                del diff_amp, amp_patch, ph_patch, probe, _probe_pos, norm, scale

                if device.type == 'cuda' and i % 10 == 0:
                    torch.cuda.empty_cache()

                sample_idx += batch_size

                if i % 10 == 0:
                    print(f'Processed batch {i}/{len(dataloader)} ({sample_idx}/{total_samples} samples)')
                    if device.type == 'cuda':
                        print(f'  GPU memory: {torch.cuda.memory_allocated(device)/1024**3:.2f} GiB allocated, {torch.cuda.memory_reserved(device)/1024**3:.2f} GiB reserved')

        # Flush to ensure all data is written to disk
        print('Flushing results to disk...')
        pred_diff.flush()
        pred_amp.flush()
        pred_ph.flush()
        gt_diff.flush()
        gt_amp.flush()
        gt_ph.flush()

        print(f'Completed {prefix} inference: {sample_idx} samples saved')

    # Save results
    output_dir = (args.output_dir or default_output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    print('Running inference on test set...')
    prefix = test_dataset.dp_file.stem.removesuffix("_dp")
    predict_and_save(model, test_loader, output_dir, prefix, img_size)


if __name__ == "__main__":
    main()
