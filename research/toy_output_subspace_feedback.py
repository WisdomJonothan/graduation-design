"""CPU-only algebra and finite-precision checks for feedback onto a learned output subspace."""

import json
import torch
import torch.nn.functional as F


def q4(x):
    scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7
    return (x / scale).round().clamp(-7, 7) * scale


def error_rows(y, estimate):
    return (y.float() - estimate.float()).square().sum(-1)


def fp32_fit(x, w, b, rank):
    teacher = F.linear(x, w, b)
    main = F.linear(q4(x), q4(w), b)
    error = teacher - main
    _, singular, vt = torch.linalg.svd(error, full_matrices=False)
    v = vt[:rank].T.contiguous()
    fitted = error - (error @ v) @ v.T
    torch.testing.assert_close(fitted.square().sum(), singular[rank:].square().sum())
    torch.testing.assert_close(v.T @ v, torch.eye(rank), atol=2e-6, rtol=2e-6)
    return v, singular


def fp32_check(x, w, b, v):
    y = F.linear(x, w, b)
    yq = F.linear(q4(x), q4(w), b)
    e = y - yq
    a = w.T @ v
    repaired = yq + (x @ a - (yq - b) @ v) @ v.T
    torch.testing.assert_close(repaired, yq + (e @ v) @ v.T, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close((y - repaired) @ v, torch.zeros_like(x @ a), atol=3e-5, rtol=0)
    torch.testing.assert_close(error_rows(y, repaired), error_rows(y, yq) - (e @ v).square().sum(-1),
                               rtol=1e-4, atol=1e-5)
    assert torch.all(error_rows(y, repaired) <= error_rows(y, yq) + 2e-5)
    return {"rows": len(x), "host_sse": e.square().sum().item(),
            "feedback_sse": (y - repaired).square().sum().item(),
            "max_protected_coordinate_error": ((y - repaired) @ v).abs().max().item()}


def bf16_check(x, w, b, v):
    x, w, b = (t.bfloat16() for t in (x, w, b))
    r_store = v.T.to(torch.bfloat16).contiguous()
    # Contract the FP32 copy of the SAME deployed rounded basis into the teacher.
    a_store = (w.float().T @ r_store.float().T).bfloat16().contiguous()
    qx, qw = q4(x.float()).bfloat16(), q4(w.float()).bfloat16()
    y, yq = F.linear(x, w, b), F.linear(qx, qw, b)
    feedback_basis = r_store.T
    assert feedback_basis.untyped_storage().data_ptr() == r_store.untyped_storage().data_ptr()
    assert not feedback_basis.is_contiguous()
    h = x @ a_store - (yq - b) @ feedback_basis
    repaired = yq + h @ r_store
    host_sse, new_sse = error_rows(y, yq), error_rows(y, repaired)
    exact_host = host_sse == 0
    storage = a_store.untyped_storage().nbytes() + r_store.untyped_storage().nbytes()
    rank = v.size(1)
    out_features, in_features = w.shape
    assert storage == 2 * rank * (in_features + out_features)
    return {"rows": len(x), "teacher": "native CPU BF16 linear including bias",
            "host_sse": host_sse.sum().item(), "feedback_sse": new_sse.sum().item(),
            "worse_rows": (new_sse > host_sse).sum().item(),
            "exact_host_rows": exact_host.sum().item(),
            "worse_among_exact_host": ((new_sse > host_sse) & exact_host).sum().item(),
            "max_positive_sse_change": (new_sse - host_sse).clamp_min(0).max().item(),
            "stored_bf16_A_and_R_bytes": storage,
            "stored_R_orthogonality_spectral_defect":
                torch.linalg.matrix_norm(r_store.float() @ r_store.float().T - torch.eye(rank), 2).item(),
            "same_R_backing_storage": True}


def coordinate_control(fit_x, hold_x, w, b, rank):
    n, k = w.shape
    budget = 2 * rank * (k + n)
    count = min(n, budget // (2*k + 2))
    assert n <= 65536 and 0 < count <= n
    fit_error = F.linear(fit_x, w, b) - F.linear(q4(fit_x), q4(w), b)
    chosen = fit_error.square().sum(0).topk(count).indices
    ids = chosen.to(torch.uint16)
    rows = w[chosen].bfloat16().contiguous()
    persistent = ids.untyped_storage().nbytes() + rows.untyped_storage().nbytes()
    assert persistent <= budget and persistent == count*(2*k+2)
    teacher = F.linear(hold_x, w, b)
    main = F.linear(q4(hold_x), q4(w), b)
    repaired = main.clone()
    repaired[:, chosen] = F.linear(hold_x, w[chosen], b[chosen])
    torch.testing.assert_close(repaired[:, chosen], teacher[:, chosen], atol=1e-5, rtol=1e-5)
    assert torch.all(error_rows(teacher, repaired) <= error_rows(teacher, main) + 1e-5)
    # Deployment indices persisted as uint16; int64 is an ephemeral indexing conversion here.
    index = ids.long()
    hold_bf = hold_x.bfloat16()
    w_bf, b_bf = w.bfloat16(), b.bfloat16()
    teacher_bf = F.linear(hold_bf, w_bf, b_bf)
    main_bf = F.linear(q4(hold_bf.float()).bfloat16(), q4(w_bf.float()).bfloat16(), b_bf)
    repaired_bf = main_bf.clone()
    repaired_bf[:, index] = F.linear(hold_bf, rows, b_bf[index])
    return {"channels": count, "stored_weight_u16_index_bytes": persistent,
            "available_bytes": budget, "macs": count*k,
            "held_fp32_sse": error_rows(teacher, repaired).sum().item(),
            "held_bf16_sse": error_rows(teacher_bf, repaired_bf).sum().item()}


def main():
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(23061)
    k, n, rank = 48, 32, 7
    w = torch.randn(n, k, generator=gen)
    b = torch.randn(n, generator=gen) * 3
    fit_x = torch.randn(24, k, generator=gen)
    hold_x = torch.randn(80, k, generator=gen) * torch.linspace(.5, 2.5, k)
    v, singular = fp32_fit(fit_x, w, b, rank)
    fit = fp32_check(fit_x, w, b, v)
    hold = fp32_check(hold_x, w, b, v)
    assert abs(fit["feedback_sse"] / singular[rank:].square().sum().item() - 1) < 2e-6
    # A16 activation: the same correction collapses to X times a fixed rank-r weight error.
    yq = F.linear(hold_x, q4(w), b)
    correction_feedback = (hold_x @ (w.T @ v) - (yq - b) @ v) @ v.T
    correction_weight = hold_x @ ((w - q4(w)).T @ v) @ v.T
    torch.testing.assert_close(correction_feedback, correction_weight, rtol=3e-5, atol=2e-5)
    # In one shared coordinate system, the two oracle terms use the same output projector.
    qx, qw = q4(hold_x), q4(w)
    yq4 = F.linear(qx, qw, b)
    feedback = (hold_x @ (w.T @ v) - (yq4 - b) @ v) @ v.T
    terms = (qx @ ((w - qw).T @ v) + (hold_x - qx) @ (w.T @ v)) @ v.T
    torch.testing.assert_close(feedback, terms, rtol=3e-5, atol=2e-5)
    # For MAS visual input, smooth teacher and host must be expressed in the same coordinates.
    sv = torch.linspace(.5, 2.0, k)
    st = sv.flip(0)
    z, qt, wv = hold_x / sv, q4(w * st), w * sv
    qz = q4(z)
    ym = F.linear(qz, qt, b)
    physical_feedback = (hold_x @ (w.T @ v) - (ym - b) @ v) @ v.T
    smoothed_terms = (qz @ ((wv - qt).T @ v) + (z - qz) @ (wv.T @ v)) @ v.T
    torch.testing.assert_close(physical_feedback, smoothed_terms, rtol=3e-5, atol=2e-5)
    # Fit in a nontrivial activation-error regime. Test rows on the representable INT4 grid
    # have a perfect native-BF16 host. Rounded factors and GEMMs can disturb that result.
    w_exact = torch.randint(-7, 8, (n, k), generator=gen).float()
    w_exact[:, 0] = 7
    grid_x = torch.randint(-7, 8, (96, k), generator=gen).float()
    grid_x[:, 0] = 7
    vg, _ = fp32_fit(fit_x, w_exact, b, rank)
    border = bf16_check(grid_x, w_exact, b, vg)
    assert border["exact_host_rows"] == len(grid_x) and border["worse_among_exact_host"] > 0
    nobias = bf16_check(grid_x, w_exact, torch.zeros_like(b), vg)
    assert nobias["exact_host_rows"] == len(grid_x) and nobias["worse_among_exact_host"] > 0
    match = rank * (k + n) // (k + 2*n)
    assert match * (k + 2*n) <= rank * (k + n) < (match + 1) * (k + 2*n)
    return {"scope": "synthetic CPU only; uncentered fit residual, pre-bias teacher weights",
            "seed": 23061, "pytorch": torch.__version__, "k": k, "n": n, "rank": rank,
            "fit_fp32": fit, "holdout_fp32": hold, "holdout_bf16": bf16_check(hold_x, w, b, v),
            "equal_macs_holdout_fp32": fp32_check(hold_x, w, b, v[:, :match]),
            "equal_macs_holdout_bf16": bf16_check(hold_x, w, b, v[:, :match]),
            "coordinate_control": coordinate_control(fit_x, hold_x, w, b, rank),
            "exact_host_bf16_counterexample": border,
            "zero_bias_exact_host_bf16_counterexample": nobias,
            "weight_only_equivalence_check": "passed",
            "two_error_terms_common_coordinates_check": "passed",
            "mas_distinct_scales_coordinate_check": "passed",
            "macs_per_vision_row_excluding_main_and_elementwise": {
                "old_cmc": rank*(k+n), "equal_bytes_feedback": rank*(k+2*n),
                "non_exceeding_feedback_rank": match, "non_exceeding_feedback_macs": match*(k+2*n)}}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
