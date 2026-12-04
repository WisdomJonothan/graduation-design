"""Author global per-token activation call, without additional grouping."""
def quantize_activation(quantizer, modality, value, *, group_width=64):
    if modality not in ('audio','vision','text'):
        raise ValueError('Unknown route')
    return quantizer(value)
