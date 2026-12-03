"""Change only SplitQ isolated-branch precision before checkpoint fusion."""

import hashlib


def tensor_digest(value):
    tensor = value.detach().cpu().contiguous()
    hasher = hashlib.sha256()
    hasher.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
    hasher.update(tensor.view(__import__("torch").uint8).numpy().tobytes())
    return hasher.hexdigest()


def configure_isolated_bits(module, weight_bits, activation_bits):
    if weight_bits not in (4, 8) or activation_bits not in (4, 8):
        raise ValueError("Expected 4 or 8 bits on each isolated-branch quantizer")
    if module._eval_mode or hasattr(module, "isolated_weight"):
        raise RuntimeError("Precision must change on unfused base weights, before reparameterization")
    assert module.weight_quantizer.bits == module.act_quantizer.bits == 4
    assert module.iso_weight_quantizer.bits == module.act_iso_quantizer.bits == 8
    if weight_bits != 8:
        module.iso_weight_quantizer.configure(weight_bits, perchannel=True, sym=True, mse=False)
    if activation_bits != 8:
        from splitq.quantization.quantizers import get_qmin_qmax

        quantizer = module.act_iso_quantizer
        quantizer.bits = activation_bits
        quantizer.q_max, quantizer.q_min = get_qmin_qmax(activation_bits, quantizer.sym)


def install(weight_bits, activation_bits):
    """Install process-local constructor/fusion hooks; leave the source checkout intact."""
    from splitq.quantization.linear import SplitQLinear

    original_init = SplitQLinear.__init__
    original_fuse = SplitQLinear.reparameterize
    records = []

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        configure_isolated_bits(self, weight_bits, activation_bits)

    def fuse(self, *args, **kwargs):
        if self._eval_mode:
            raise RuntimeError("Refusing to quantize an already fused SplitQ weight")
        assert self.iso_weight_quantizer.bits == weight_bits
        assert self.act_iso_quantizer.bits == activation_bits
        source = tensor_digest(self.linear.weight)
        original_fuse(self, *args, **kwargs)
        auxiliary = {name: tensor_digest(getattr(self, name)) for name in
                     ("L1_cws", "L2_cws", "L1_mac", "L2_mac")}
        records.append({"module": self.layer_name, "base_unfused_weight_sha256": source,
                        "main_fused_weight_sha256": tensor_digest(self.linear.weight),
                        "isolated_mask_sha256": tensor_digest(self.isolated_mask) if self.isolated_mask is not None else None,
                        "isolated_fused_weight_sha256": tensor_digest(self.isolated_weight) if self.isolated_weight is not None else None,
                        "main_parameters": self.linear.weight.numel(),
                        "isolated_parameters": self.isolated_weight.numel() if self.isolated_weight is not None else 0,
                        "cws_mac_sha256": auxiliary, "isolated_weight_bits": weight_bits,
                        "isolated_activation_bits": activation_bits})

    SplitQLinear.__init__, SplitQLinear.reparameterize = initialize, fuse
    return records
