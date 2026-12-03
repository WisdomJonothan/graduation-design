"""Replace the vision CMC with physical-input feedback in the retained native CMC output space."""

import hashlib
import inspect
import json
from pathlib import Path
import textwrap
import types

import torch
import torch.nn.functional as F


REFERENCE_NAMES = {"model.language_model.layers.0.self_attn.k_proj", "model.language_model.layers.4.mlp.gate_proj"}
BUDGET = 262545408


def require(ok, message):
    if not ok:
        raise ValueError(message)


def feedback_coefficients(w, old_r):
    """Use exactly the six-projection probe's sign-canonical FP64 QR on native BF16 old R."""
    require(old_r.device.type == w.device.type == "cpu" and w.dtype == old_r.dtype == torch.bfloat16,
            "Build the same basis from the physical BF16 W and the runtime BF16 CMC rows")
    q, tri = torch.linalg.qr(old_r.double().T, mode="reduced")
    singular = torch.linalg.svdvals(tri)
    require(singular[-1] > singular[0] * max(old_r.shape) * torch.finfo(torch.float64).eps,
            "Native BF16 CMC row prefix is rank deficient")
    v = (q * torch.where(tri.diagonal() >= 0, 1., -1.)).contiguous()
    defect = float(torch.linalg.matrix_norm(v.T @ v - torch.eye(v.size(1), dtype=v.dtype), 2))
    require(defect <= 1e-9, "CMC row-space orthogonalization failed")
    a = (w.double().T @ v).bfloat16().contiguous()
    r = v.T.bfloat16().contiguous()
    require(torch.isfinite(a).all() and torch.isfinite(r).all(), "Nonfinite stored feedback factor")
    require(r.untyped_storage().data_ptr() == r.T.untyped_storage().data_ptr() and
            sum(t.untyped_storage().nbytes() for t in (a, r)) == 2 * r.shape[0] * sum(w.shape),
            "Feedback must store exactly two BF16 matrices")
    return a, r


def feedback_delta(layer, physical_x, main, image_mask, route):
    # The original model constructs the visual mask by expanding a per-token indicator across K.
    if physical_x.shape[1] == 1 or route is None or route[1] is None:
        return 0
    active = image_mask[..., 0]
    x = physical_x[active]
    if not x.shape[0]:
        return 0
    y = main[active]
    prebias = y if layer.bias is None else y - layer.bias
    delta = (x @ layer.Lv - prebias @ layer.Rv.T) @ layer.Rv
    output = torch.zeros_like(main)
    output[active] = delta
    return output


def patched_forward(author_class):
    original = textwrap.dedent(inspect.getsource(author_class.forward_mas_infer))
    target = ("        xvL = torch.matmul(input_vision, self.Lv)\n"
              "        xvLR = torch.matmul(xvL, self.Rv).to(cur_dtype)")
    require(original.count(target) == 1 and original.count("out = out_text + out_vision + out_audio") == 1,
            "Unrecognized author inference source or main branch bias/add order")
    code = original.replace(target, "        xvLR = feedback_delta(self, input, out, image_mask, multi_modal_mask)")
    scope = {"torch": torch, "feedback_delta": feedback_delta}
    exec(compile(code, "<visual-cmc-output-feedback>", "exec"), scope)
    return scope["forward_mas_infer"]


def attach(module, pair, forward):
    device = module.q_weight.device
    require(module.La is None and module.Ra is None and all(
        t.dtype == torch.bfloat16 and t.shape == prior.shape for t, prior in zip(pair, (module.Lv, module.Rv))
    ), "Feedback is restricted to the existing VL visual CMC slots")
    module.Lv, module.Rv = (t.to(device=device) for t in pair)
    module.forward_mas_infer = types.MethodType(forward, module)


def scalar_quantizer(value, order):
    """Independent grouped native A4 reference on one routed input."""
    from quantize.quantizer import UniformAffineQuantizer

    q = UniformAffineQuantizer(n_bits=4, symmetric=True, dynamic_method="per_token")
    order = order.to(value.device)
    grouped = value.index_select(-1, order).reshape(*value.shape[:-1], -1, 64)
    return q(grouped).reshape_as(value).index_select(-1, torch.argsort(order))


@torch.no_grad()
def reference_cases(layer, orders, feedback):
    """Drive an actual author QuantLinear and compare against explicit main and visual corrections."""
    k, dev = layer.in_features, layer.q_weight.device
    physical = torch.sin(torch.arange(6 * k, dtype=torch.float32) * .019).to(torch.bfloat16).reshape(1, 6, k).to(dev)
    rows = torch.tensor([[False, True, False, True, True, False]], device=dev)
    mixed = rows.unsqueeze(-1).expand_as(physical)
    results = {}
    for label, x, route in (("mixed", physical, (None, mixed, ~mixed)), ("text", physical, None),
                            ("decode", physical[:, 1:2], (None, mixed[:, 1:2], ~mixed[:, 1:2]))):
        actual = layer(x, route)
        image = mixed if label == "mixed" else torch.zeros_like(x, dtype=torch.bool)
        visual = torch.where(image, x, 0)
        text = torch.where(image, 0, x)
        qt = scalar_quantizer(text / layer.text_smooth_scale, orders["text"])
        qv = scalar_quantizer(visual / layer.vision_smooth_scale, orders["image"])
        yt = F.linear(qt, layer.q_weight, layer.bias)
        yv = F.linear(qv, layer.q_weight)
        main = (yt + yv) + F.linear(torch.zeros_like(x), layer.q_weight)
        if feedback:
            expected = main.clone()
            if label == "mixed":
                y = main[rows]
                before_bias = y if layer.bias is None else y - layer.bias
                expected[rows] = y + (x[rows] @ layer.Lv - before_bias @ layer.Rv.T) @ layer.Rv
        else:
            expected = main + ((visual / layer.vision_smooth_scale) @ layer.Lv) @ layer.Rv
        require(torch.isfinite(actual).all() and torch.equal(expected, actual),
                f"Native {dev} {label} layer differs from independent BF16 formula; max error "
                f"{(expected.float()-actual.float()).abs().max().item()}")
        require(torch.equal(actual[~image[..., 0]], main[~image[..., 0]]), "Text positions changed")
        results[label] = {"exact": True, "text_rows": int((~image[..., 0]).sum()), "image_rows": int(image[..., 0].sum())}
    return results


class SingleLayer:
    def __init__(self, name, layer):
        self.name, self.layer = name, layer

    def named_modules(self):
        return iter(((self.name, self.layer),))


def configured_cpu_copy(name, gpu_layer, orders, configure):
    from quantize.int_linear import QuantLinear

    n, k = gpu_layer.q_weight.shape
    raw = torch.nn.Linear(k, n, bias=False, device="meta", dtype=torch.bfloat16)
    wargs = dict(n_bits=4, symmetric=True, dynamic_method="per_channel", per_channel_axes=[0], group_size=0)
    aargs = dict(n_bits=4, symmetric=True, dynamic_method="per_token")
    layer = QuantLinear(raw, wargs, aargs, mode="infer")
    for key in ("q_weight", "bias", "text_smooth_scale", "vision_smooth_scale", "audio_smooth_scale", "Lv", "Rv"):
        value = getattr(gpu_layer, key)
        setattr(layer, key, value.detach().cpu() if value is not None else None)
    layer.weight = torch.empty(0, dtype=torch.bfloat16)
    layer.set_quant_state(True, True)
    configure(SingleLayer(name, layer), {name: 64}, {name: orders}, k // 64, {name: (n,k)}, separate_orders=True)
    return layer


@torch.inference_mode()
def install(modules, model_path, author_dir, arm, output, mappings, *, configure_cpu):
    from quantize.int_linear import QuantLinear
    from fit_widths import load_weight

    require(arm in ("original", "feedback") and len(modules) == 252 and
            Path(inspect.getfile(QuantLinear)).resolve() == (author_dir / "quantize/int_linear.py").resolve(),
            "Expected the original 3B MASQuant author module")
    forward = patched_forward(QuantLinear)
    index = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
    proof, count, storage, extra_macs = {}, 0, 0, 0
    threads = torch.get_num_threads()
    try:
        # The local six-projection evidence used the CPU FP64 reference and six BLAS threads.
        torch.set_num_threads(6)
        for name, mod in modules:
            if name.endswith(".down_proj"):
                require(mod.Lv is None and mod.Rv is None, "down_proj must retain no visual branch")
                continue
            k, n = mod.in_features, mod.out_features
            rank = max(32, int(min(k, n) * .05))
            require(mod.Lv.shape == (k, rank) and mod.Rv.shape == (rank, n) and
                    mod.Lv.dtype == mod.Rv.dtype == mod.q_weight.dtype == torch.bfloat16,
                    "Incoming visual compensation does not match native rank-.05 BF16 factors")
            tested = name in REFERENCE_NAMES
            if tested:
                cpu = configured_cpu_copy(name, mod, mappings[name], configure_cpu)
                proof[name] = {"bias": mod.bias is not None, "reference_input": "synthetic mixed native-shape rows",
                               "original_cpu": reference_cases(cpu, mappings[name], False),
                               "original_gpu": reference_cases(mod, mappings[name], False)}
            if arm == "feedback":
                w = load_weight(model_path, index, name, "cpu")
                pair = feedback_coefficients(w, mod.Rv.detach().cpu().contiguous())
                attach(mod, pair, forward)
                if tested:
                    attach(cpu, pair, forward)
                    proof[name].update(feedback_cpu=reference_cases(cpu, mappings[name], True),
                                       feedback_gpu=reference_cases(mod, mappings[name], True))
            count += 1
            storage += sum(t.untyped_storage().nbytes() for t in (mod.Lv, mod.Rv))
            extra_macs += rank * (k + (2 if arm == "feedback" else 1) * n)
    finally:
        torch.set_num_threads(threads)
    require(set(proof) == REFERENCE_NAMES and count == 216 and storage == BUDGET and
            extra_macs == (227745792 if arm == "feedback" else 131272704), "Unexpected rank, storage or MAC count")
    record = {"arm": arm, "projection_count": 252, "compensated_projection_count": count,
              "retained_bf16_bytes": storage, "correction_gemms_per_vision_row": 3 if arm == "feedback" else 2,
              "correction_macs_per_vision_row": extra_macs,
              "feedback_coordinates": "physical unquantized x and original physical BF16 W",
              "basis": "BF16-cast retained author R, CPU FP64 sign-canonical QR, BF16 A=W.T@V and R=V.T",
              "backend_check": proof, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with (output / "feedback-runtime.json").open("x", encoding="utf8") as stream:
        json.dump(record, stream, indent=2)
    return record
