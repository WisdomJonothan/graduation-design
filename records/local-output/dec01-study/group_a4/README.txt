Independent group-A4 controls, CPU preparation only; no GPU launched.
Four variants: author per-token A4; contiguous group64; group64 with shared calibrated channel permutation; group64 with image/text permutations. All252 weight quantizers/weights/scales and216CMC unchanged from A8-scale+matchingCMC W4A4. Inverse permutation restores channels BEFORE GEMM. CMC uses original unquantized scaled input and remains untouched. This is activation grouping, not pure per-token W4A4 equivalent budget.

Fixed calibration definition: on original128 cache, actual unmodified per-token model input to each activation quantizer; per nonzero token e_c=z_c^2/mean_c(z_c^2), mean within sample, then equal sample mean. Stable descending sort, no labels/scores. Shared ranking is equal modality average. No parameter selection from development scores. Author down_proj has no image mask and routes all tokens to text; image statistics absent and fallback=text is explicitly recorded. Do not describe down fallback as independently calibrated image mapping.

CPU executed tests passed: identity mapping equals contiguous group64, noquant inverse restores exact input, allzero row remainszero, shape preserved, group quant exactly matches author quantizer. Calibration/evaluation CLI syntax checked but GPU not executed.
Commands to schedule later:
python run_group_a4.py calibrate --mapping /ABS/new-mapping.pt
python run_group_a4.py evaluate --mapping /ABS/new-mapping.pt --variant per-token --output /ABS/new-pertoken
Repeat with group64/shared/modal and fresh directories. Uses original same32 plan, nativeEOS, max128. Per-token reference also requires frozen mapping file for common provenance; do not rerun estimator per variant.

Budget/cost: baseline252 scales per token; grouping sum(input_dim/64) dynamic scales per token, materialized in quantizer. Shared permutation per layer input_dim int64 entries; modal twice that, inverse permutation adds same size. Installer caches only selected permutations and inverses: shared16*sum(input_dim) bytes, modal32*sum(input_dim) bytes; CPU mapping additionally stores FP64 energies. Add gather+inverse-gather and group minmax/scale operations; no claim of packed-int4 kernel speed. Metadata emits per-layer-derived counts after loading actual model. Zero rows retain author min-step behavior. No clip hooks or fast-decode hook composition enabled.

Extra scale/perm budget must be reported against MAS baseline; lower error with more group scales is not evidence of equal-budget improvement. Mapping calibration is an additional128 passes and must be counted separately. This preparation neither tunes group size nor assesses accuracy.
