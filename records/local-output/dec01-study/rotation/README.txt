Rotation candidate preparation — 2026-12-01

Status: standalone single-linear prototype, CPU self-tests passed; NOT an integrated model or validated accuracy improvement. Author files unchanged. No server GPU used.

Files: rotation_probe.py. Local test: python rotation_probe.py --self-test
Passed double-precision equivalent rotation+scaling, full-rank no-quant compensation, full-rank W4 compensation with activation quantization disabled.

Algebra: shared fixed R=D Hblock, orthogonal; z_m=(x/s_m)R; W_m=(W*s_m)R. Main Q4(z_m) Q4(W_t)^T. Visual compensation target Delta=(W_v-Q4(W_t))^T; rank-r L R_c approximates Delta, and compensation uses unquantized z_v L R_c. Thus existing MAS CMC MUST NOT be reused after rotation. Bias is added once, including image positions. Text has no vision compensation. Main W/A both 4bit; compensation remains floating and rank follows max(32,int(min(in,out)*.2)), upper bounded by matrix dimension. This preserves matrix counts/ranks for supported dimensions, not necessarily measured runtime.

Whitening: collect rotated scaled vision activation covariance, with T_rot.T T_rot=E[z_rot.T z_rot]. If original T matches the SAME sv, then T_rot=T_original R is a valid factor, so explicit dense R is unnecessary: rotate(T_original,signs,block). Do not reuse white matrix from a different scale source. Without white_rotated, this script deliberately uses identity and marks it; identity results are an ablation, not equivalent to author's whitened CMC. Singular white factor causes solve failure; no silent regularization.

Input artifact: trusted torch file dict W(out,in), st(in), sv(in), optional white_rotated(in,in), all matching model revision. Output is candidate state only. A8 MAS scales are a reasonable first diagnostic because saved A4 scales include extreme small values; label A8-calibrated W4A4+rotation, not original A4 recipe. Rotation cannot guarantee repair of a catastrophic inverse scale.

GPU build command (NOT executed):
CUDA_VISIBLE_DEVICES=2 /homeC/wujiaheng/masquant-repro/.venv-fa312/bin/python rotation_probe.py --input /ABS/trusted-linear-input.pt --output /ABS/new-rotated-state.pt --device cuda --seed 2 --block 128
Check GPU availability first. No permission/assumption is made to write another user's homeB directory; use current authorized project directory.

Integration obligations before any score claim:
1 Freeze same 252 decoder linears, untouched vision/head/attention products and floating dtype. Apply R to each full-token scaled modality input and corresponding weight; do not apply R twice. Batch/image masks and decode semantics must match author wrapper.
2 Rebuild all 216 visual CMC branches with exact same scales, rotated whitening and rank; retain no-CMC down_proj convention. Count factor bytes, dynamic transforms and any cached extra weights.
3 Main quantizer here matches author's row/token symmetric convention incl scale clamp and [-7,8] reconstructed grid. It is floating fake quantization, no int4 packing/kernel speed claim.
4 BF16 butterfly rounding adds error; test actual BF16 unquantized outputs against author float baseline before quantized evaluation. CPU tests only establish FP64 algebra.
5 Compare to identical A8-scale W4A4 baseline with newly built matching CMC, same calibration data/seed/prompt/EOS/score; do not contrast with old A4-scale baseline and attribute all gain to rotation.
6 Full torch.linalg.svd whitened residual may require substantial memory/time. No 3090 peak-memory guarantee. Auxiliary storage is floating; actual packing absent.

Remaining work: tensor extraction adapter, full-model module replacement and per-layer BF16 validation, calibration whiten provenance, full prediction tests. This preparation does not make an end-to-end executable experiment yet.

Full-model adapter added after initial prototype:
rotation_full.py build/eval and run_rotation.sh uploaded to authorized /homeC/wujiaheng/masquant-repro. No GPU process started. Defaults original A4 checkpoint and its white-matrix; A8 is an explicitly separate factor with four ROT_* overrides.
Build uses author's _svd/_low_rank including clamp convention, rotates original matching white factor, writes each of216 FP64 factor pairs atomically and validates manifest on retry. Requires5GiB free; incomplete build reruns missing modules, does not silently skip singular solves. Full model has252 quantized linears and216 CMC branches.
Evaluator keeps existing same32 question plan and native EOS (EOS_BIAS=0). A first-prompt BF16 noquant equivalence gate compares same quantized-decoder wrapper with plain F.linear vs rotated/scaled noquant linears; relative final-logit error must be<.05. Threshold is a declared numerical gate, not proof of exact BF16 equivalence. Failure leaves evidence and stops before score collection. Rotation butterfly computes FP32 then casts BF16. Explicitly records same-wrapper comparison, not original FA2 baseline.
Retry after evaluation failure requires a NEW ROT_OUTPUT directory (no appending predictions). Reuse completed ROT_WORK only with identical manifest. If code/scale/white changes choose NEW ROT_WORK. The full white file is mmap loaded; sha256 streaming adds startup I/O but avoids trusting cache names. Run root .venv-fa312; no package modification.
Remaining validation: actual GPU build/run, first real prompt gate, model input/bit coverage runtime assertions; not executed by this child. No demonstrated accuracy improvement.
Server CPU preflight passed:216 source/white keys and dimensions, effective trans_scales equality, down ones, rank409 q/o and51 k/v. /homeB/wujiaheng has339GiB free at check. Default work changed to/homeB/wujiaheng/masquant-rotation-a4-20261201. Both shell and Python EOS_BIAS=0; native baseline, not EOS+2. Server bash -n and py_compile passed. Full preflight saved server rotation_cpu_preflight.json. GPU unstarted.
