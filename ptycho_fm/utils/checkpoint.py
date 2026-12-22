"""State dictionary migrations shared by inference and checkpoint tooling."""

import torch

LEGACY_AMP_PHASE_KEYS = {
    "log_scale_amp": "amp_scale",
    "log_scale_ph": "ph_scale",
    "offset_amp": "amp_offset",
}


def rename_keys(state_dict, key_map):
    renamed = []
    for old_key, new_key in key_map.items():
        if old_key in state_dict and new_key not in state_dict:
            state_dict[new_key] = state_dict.pop(old_key)
            renamed.append((old_key, new_key))
    return renamed


def convert_decoder_output_to_linear(state_dict):
    """Convert separate decoder weights from [out, in, 1, 1] to [out, in] in place."""
    converted = []
    for key, weight in state_dict.items():
        if not any(
            key == name or key.endswith("." + name)
            for name in ("amp_decoder.output.weight", "ph_decoder.output.weight")
        ):
            continue
        if not isinstance(weight, torch.Tensor):
            raise TypeError(f"Expected a tensor for {key}, got {type(weight).__name__}")
        if weight.ndim == 2:
            continue
        if weight.ndim != 4 or weight.shape[2:] != (1, 1):
            raise ValueError(
                f"Cannot convert {key} with shape {tuple(weight.shape)} to Linear: "
                "expected a pointwise Conv2d weight with singleton kernel dimensions."
            )
        state_dict[key] = weight[:, :, 0, 0]
        converted.append((key, tuple(weight.shape), tuple(state_dict[key].shape)))
    return converted
