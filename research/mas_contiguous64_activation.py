"""Apply MASQuant's original dynamic activation quantizer independently to channel groups."""


def quantize_activation(quantizer, modality, value, *, group_width=64):
    if modality not in ("audio", "vision", "text"):
        raise ValueError(f"Unexpected modality {modality}")
    if group_width <= 0 or value.shape[-1] % group_width:
        raise ValueError(
            f"Cannot group the last dimension {value.shape[-1]} into blocks of {group_width}"
        )
    if quantizer.n_bits >= 16 or not quantizer.enable:
        return quantizer(value)
    if not (
        quantizer.n_bits == 4
        and quantizer.symmetric
        and quantizer.dynamic_method == "per_token"
        and not quantizer.group_size
        and not quantizer.lwc
        and not quantizer.disable_zero_point
    ):
        raise ValueError("Expected the original symmetric A4 per-token activation quantizer")
    grouped = value.reshape(*value.shape[:-1], value.shape[-1] // group_width, group_width)
    return quantizer(grouped).reshape_as(value)
