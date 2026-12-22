import argparse
import math

import torch

from ptycho_fm.utils.checkpoint import (
    LEGACY_AMP_PHASE_KEYS,
    convert_decoder_output_to_linear,
    rename_keys,
)


def get_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        return checkpoint, None

    for key in ("state_dict", "model_state_dict", "model", "net", "weights"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value, key

    return checkpoint, None


def add_missing_current_keys(state_dict, amp_scale, ph_scale, amp_offset):
    defaults = {
        "amp_scale": math.log(amp_scale),
        "ph_scale": math.log(ph_scale),
        "amp_offset": amp_offset,
    }
    added = []
    for key, value in defaults.items():
        if key not in state_dict:
            state_dict[key] = torch.tensor(value, dtype=torch.float32)
            added.append(key)
    return added


def main():
    parser = argparse.ArgumentParser(
        description="Migrate output normalization keys and optional decoder weights in a PyTorch checkpoint."
    )
    parser.add_argument("src", help="Input .pth checkpoint path.")
    parser.add_argument("dst", help="Output .pth checkpoint path.")
    parser.add_argument(
        "--direction",
        choices=("current-to-legacy", "legacy-to-current"),
        default="current-to-legacy",
        help=(
            "current-to-legacy renames amp_scale/ph_scale/amp_offset to "
            "log_scale_amp/log_scale_ph/offset_amp. legacy-to-current does the reverse."
        ),
    )
    parser.add_argument(
        "--convert-decoder-output-to-linear",
        action="store_true",
        help=(
            "Convert standard amp/ph decoder output weights from pointwise Conv2d "
            "to Linear. Requires --direction legacy-to-current."
        ),
    )
    parser.add_argument(
        "--add-missing-current",
        action="store_true",
        help=(
            "When writing current-format keys, add missing amp_scale, ph_scale, "
            "and amp_offset defaults so older checkpoints load strictly."
        ),
    )
    parser.add_argument(
        "--amp-scale",
        type=float,
        default=0.1,
        help="Default linear amp_scale to add with --add-missing-current.",
    )
    parser.add_argument(
        "--ph-scale",
        type=float,
        default=math.pi,
        help="Default linear ph_scale to add with --add-missing-current.",
    )
    parser.add_argument(
        "--amp-offset",
        type=float,
        default=1.0,
        help="Default amp_offset to add with --add-missing-current.",
    )
    args = parser.parse_args()
    if args.convert_decoder_output_to_linear and args.direction != "legacy-to-current":
        parser.error("--convert-decoder-output-to-linear requires --direction legacy-to-current")

    checkpoint = torch.load(args.src, map_location="cpu")
    state_dict, state_key = get_state_dict(checkpoint)

    if not isinstance(state_dict, dict):
        raise TypeError(
            f"Expected checkpoint to contain a state_dict mapping, got {type(state_dict).__name__}."
        )

    if args.direction == "legacy-to-current":
        key_map = LEGACY_AMP_PHASE_KEYS
    else:
        key_map = {value: key for key, value in LEGACY_AMP_PHASE_KEYS.items()}

    renamed = rename_keys(state_dict, key_map)
    converted = []
    if args.convert_decoder_output_to_linear:
        converted = convert_decoder_output_to_linear(state_dict)
    added = []
    if args.add_missing_current:
        if args.direction != "legacy-to-current":
            raise ValueError("--add-missing-current can only be used with --direction legacy-to-current")
        added = add_missing_current_keys(
            state_dict,
            amp_scale=args.amp_scale,
            ph_scale=args.ph_scale,
            amp_offset=args.amp_offset,
        )

    if state_key is None:
        torch.save(state_dict, args.dst)
    else:
        checkpoint[state_key] = state_dict
        torch.save(checkpoint, args.dst)

    if renamed:
        for old_key, new_key in renamed:
            print(f"{old_key} -> {new_key}")
    else:
        print("No keys renamed.")

    if added:
        for key in added:
            print(f"Added missing key: {key}")

    if args.convert_decoder_output_to_linear:
        if converted:
            for key, old_shape, new_shape in converted:
                print(f"Converted {key}: {old_shape} -> {new_shape}")
        else:
            print("No decoder output weights needed conversion.")

    print(f"Saved: {args.dst}")


if __name__ == "__main__":
    main()
