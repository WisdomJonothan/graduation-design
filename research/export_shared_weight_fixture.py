"""Export independent integer and BF16 oracles for one physical INT4 weight bank (CPU)."""

import argparse
import hashlib
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


PROJECTION = "model.language_model.layers.18.self_attn.q_proj"
MAPPING_SHA = "bfb7e957e77d7289ac10be18878dd0dac8a50ba5e6ddf66e27c6d9ac75148621"
SOURCE_SHA = {
    "text": "2644df2259a6bbc640fc559d40ca2a1ba576e8ee532f915c42d4b625ee80ade5",
    "image": "97fb2c487730d55db8d7e0ea2a96654676a11827edf43a41c09ac67fe3b245bd",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_original(path, kind):
    require(digest(path) == SOURCE_SHA[kind], f"Unexpected source fixture: {path}")
    with path.open("rb") as f:
        m, n, k, width = struct.unpack("<4I", f.read(16))
        require((m, n, k, width) == (16, 256, 2048, 64), "Unexpected projection slice")
        g = k // width

        def take(dtype, shape):
            return np.fromfile(f, dtype, int(np.prod(shape))).reshape(shape)

        a = take("u1", (g, m, width))
        w = take("u1", (g, n, width))
        sa = take("<f4", (g, m))
        sw = take("<f4", (n,))
        require(not f.read(1), "Trailing data")
    return a, w, sa, sw


def order_channels(grouped):
    return grouped.transpose(1, 0, 2).reshape(grouped.shape[1], -1)


def pack(x):
    require(x.dtype == np.uint8 and x.max() <= 15, "Out-of-range U4 code")
    return x[..., ::2] | (x[..., 1::2] << 4)


def real_inputs(args):
    require(digest(args.mapping) == MAPPING_SHA, "Expected frozen A8 mapping")
    saved = torch.load(args.mapping, map_location="cpu", weights_only=True)["mappings"][PROJECTION]
    inputs, orders = [], []
    for kind in ("text", "image"):
        path = args.fixture_dir / f"VL3B-layer18-q_proj-{kind}-width64.bin"
        inputs.append(read_original(path, kind))
        orders.append(saved[kind].numpy())
    return inputs, orders


def synthetic_edge():
    # Both a partial second 16-row tile and a partial last eight-column tile.
    rng = np.random.default_rng(1024)
    m, n, k = 17, 13, 192
    orders = [rng.permutation(k), rng.permutation(k)]
    canonical = rng.integers(0, 16, (n, k), np.uint8)
    canonical[0, :3] = [0, 7, 15]
    sw = np.arange(1, n + 1, dtype=np.float32) / 128
    inputs = []
    for order in orders:
        w = canonical[:, order].reshape(n, -1, 64).transpose(1, 0, 2)
        a = rng.integers(0, 16, (k // 64, m, 64), np.uint8)
        a[:, 0, :3] = [0, 7, 15]
        sa = rng.integers(1, 32, a.shape[:2]).astype(np.float32) / 64
        inputs.append((a, w, sa, sw.copy()))
    return inputs, orders


def dequantized_bf16_reference(a, w, sa, sw, order):
    # The author's elementwise dequantization rounds to BF16 before F.linear.
    # The canonical reference undoes each permutation *after* per-group dequantization.
    def bf(x):
        return torch.from_numpy(np.ascontiguousarray(x)).to(torch.bfloat16)

    aa = ((bf(a) - 7) * bf(sa)[..., None]).transpose(0, 1).reshape(a.shape[1], -1)
    ww = ((bf(w) - 7) * bf(sw)[None, :, None]).transpose(0, 1).reshape(w.shape[1], -1)
    inverse = torch.from_numpy(np.argsort(order))
    return (F.linear(aa, ww).float().numpy(),
            F.linear(aa.index_select(1, inverse), ww.index_select(1, inverse)).float().numpy())


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="source", required=True)
    real = sub.add_parser("real")
    real.add_argument("--fixture-dir", required=True, type=Path)
    real.add_argument("--mapping", required=True, type=Path)
    edge = sub.add_parser("edge")
    for parser in (real, edge):
        parser.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    inputs, orders = real_inputs(args) if args.source == "real" else synthetic_edge()
    g, m, width = inputs[0][0].shape
    n, k = inputs[0][1].shape[1], g * width
    for order in orders:
        require(order.dtype.kind in "iu" and np.array_equal(np.sort(order), np.arange(k)),
                "Expected a permutation of the original channels")
    r = np.argsort(orders[0])[orders[1]]
    require(np.any(r // width != np.arange(k) // width), "No cross-group remap to test")
    require(np.array_equal(order_channels(inputs[0][1])[:, r], order_channels(inputs[1][1])),
            "Image codes do not match a gather from the original text bank")
    require(np.array_equal(inputs[0][3], inputs[1][3]), "Different weight scales")
    arrays = [r.astype("<u2"), pack(inputs[0][1]), inputs[0][3].astype("<f4")]
    for (a, w, sa, sw), order in zip(inputs, orders):
        require(np.isfinite(sa).all() and (sa > 0).all() and
                np.isfinite(sw).all() and (sw > 0).all(), "Invalid scales")
        require(np.array_equal(sa, torch.from_numpy(sa).bfloat16().float().numpy()) and
                np.array_equal(sw, torch.from_numpy(sw).bfloat16().float().numpy()),
                "Source BF16 scales did not round-trip")
        ac, wc = a.astype(np.int32), w.astype(np.int32)
        # Each oracle uses the ORIGINAL modality bank, independent of r and the GPU packet builder.
        raw = ac @ wc.transpose(0, 2, 1)
        centered = (ac - 7) @ (wc.transpose(0, 2, 1) - 7)
        fp64 = (centered * sa.astype(np.float64)[..., None]).sum(axis=0) * sw
        sorted_bf, canonical_bf = dequantized_bf16_reference(a, w, sa, sw, order)
        arrays.extend((pack(a), sa.astype("<f4"), w.sum(axis=2).astype("<u2"),
                       raw.astype("<i4"), centered.astype("<i4"), fp64.astype("<f8"),
                       sorted_bf.astype("<f4"), canonical_bf.astype("<f4")))
    # All validations finish before opening a new output. Only one weight bank is serialized.
    with args.output.open("xb") as stream:
        stream.write(struct.pack("<4s5I", b"MQW1", int(args.source == "edge"), m, n, k, width))
        for array in arrays:
            np.ascontiguousarray(array).tofile(stream)
    print(f"{args.source} m={m} n={n} k={k} W={n*k//2}B sha256={digest(args.output)}")


if __name__ == "__main__":
    main()
