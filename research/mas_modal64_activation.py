"""Frozen modality ordering plus native contiguous-64 A4, in both training and inference."""


def bind_orders(quantizer, text, image):
    import torch
    if text.dtype != torch.int64 or image.dtype != torch.int64 or text.shape != image.shape:
        raise ValueError('Expected equally sized int64 permutations')
    size = text.numel()
    expected = torch.arange(size, device=text.device)
    if size % 64 or not torch.equal(text.sort().values, expected) or not torch.equal(image.sort().values, expected.to(image.device)):
        raise ValueError('Invalid group64 permutations')
    for kind, order in (('text',text),('image',image)):
        quantizer.register_buffer('_mas_modal_'+kind+'_order',order.clone(),persistent=False)
        quantizer.register_buffer('_mas_modal_'+kind+'_inverse',torch.argsort(order),persistent=False)


def quantize_activation(quantizer, modality, value, *, group_width=64):
    if modality not in ('audio','vision','text') or group_width != 64:
        raise ValueError('Expected VL modality and width64')
    if quantizer.n_bits >= 16 or not quantizer.enable:
        return quantizer(value)
    if not (quantizer.n_bits == 4 and quantizer.symmetric and quantizer.dynamic_method == 'per_token'
            and not quantizer.group_size and not quantizer.lwc and not quantizer.disable_zero_point):
        raise ValueError('Expected original symmetric dynamic A4 quantizer')
    kind = 'image' if modality == 'vision' else 'text'
    order = getattr(quantizer,'_mas_modal_'+kind+'_order')
    inverse = getattr(quantizer,'_mas_modal_'+kind+'_inverse')
    if order.device != value.device or order.numel() != value.shape[-1]:
        raise ValueError('Frozen ordering device or projection width differs')
    z = value.index_select(-1,order)
    z = quantizer(z.reshape(*z.shape[:-1],z.shape[-1]//64,64)).reshape_as(value)
    return z.index_select(-1,inverse)
