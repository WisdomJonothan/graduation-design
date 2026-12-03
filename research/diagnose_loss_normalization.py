"""CPU-only coefficient audit; no model gradients or training are claimed."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUTHOR = Path('D:/MASQuant复现/作者源码')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    counts_path = HERE/'20261202/fit-population/widths.json'
    counts = json.loads(counts_path.read_text(encoding='utf8'))['source_token_counts']
    t, v = counts['text'], counts['image']
    total = t + v
    fractions = t/total, v/total
    # These are exact coefficients of per-modality mean MAEs for a SINGLE
    # concatenation of the population, not the actual 128 sequential losses.
    coefficients = {'public_half': [t/total, 0.5*v/total],
                    'joint_equal': [t/total, v/total],
                    'modal_mean_equal': [0.5, 0.5]}
    per_coordinate = {'public_half': [1/total, .5/total],
                      'joint_equal': [1/total, 1/total],
                      'modal_mean_equal': [1/(2*t), 1/(2*v)]}
    cosines = {}
    for a in per_coordinate:
        for b in per_coordinate:
            aa, bb = per_coordinate[a], per_coordinate[b]
            dot = t*aa[0]*bb[0]+v*aa[1]*bb[1]
            norm_a = math.sqrt(t*aa[0]**2+v*aa[1]**2)
            norm_b = math.sqrt(t*bb[0]**2+v*bb[1]**2)
            cosines[f'{a}__{b}'] = dot/(norm_a*norm_b)
    # Independent finite differences on an illustrative scalar reconstruction
    # with shared theta, to verify coefficient and Jacobian interpretation.
    # e_t=2+theta, e_v=2-theta, all residuals positive near theta=0.
    finite_diff = {}
    for name, (ct, cv) in coefficients.items():
        def loss(theta):
            return ct*abs(2+theta)+cv*abs(2-theta)
        eps = 1e-5
        numerical = (loss(eps)-loss(-eps))/(2*eps)
        analytic = ct-cv
        assert abs(numerical-analytic)<1e-9
        finite_diff[name] = {'analytic_shared_theta_gradient': analytic,
                            'central_difference': numerical}
    report = {
        'scope': 'CPU algebra from real aggregate counts. No real-model smoothing gradient was measured.',
        'model': 'Qwen2.5-VL-3B',
        'sources_sha256': {str(p):sha(p) for p in [counts_path, AUTHOR/'quantize/masquant.py',
                              AUTHOR/'models/modeling_qwen2_5_vl.py',
                              HERE/'w4a8-public-config-audit.json', Path('tmp/pdfs/masquant-paper-tabulation.txt')]},
        'real_aggregate_token_counts': counts,
        'real_aggregate_vision_over_text': v/t,
        'aggregate_only_coefficients_of_modal_means': coefficients,
        'aggregate_only_per_output_coordinate_gradient_cosines_if_no_zero_residuals': cosines,
        'modal_mean_vs_joint_equal_per_output_coordinate_reweighting': {
            'text': total/(2*t), 'image': total/(2*v),
            'text_over_image_relative_reweighting':v/t},
        'finite_difference_on_synthetic_shared_parameter': finite_diff,
        'formula_by_sample': {
            'definitions': 'D=d_t+d_v; d_m is expanded hidden-coordinate mask count; E_m=sum(abs(Yq-Yfp)*mask_m); M_m=E_m/d_m.',
            'public_half':'L0=(E_t+0.5 E_v)/D=(d_t M_t+0.5 d_v M_v)/D',
            'joint_equal':'L1=(E_t+E_v)/D=(d_t M_t+d_v M_v)/D',
            'modal_mean_equal':'L2=(M_t+M_v)/2',
            'paper_limit':'Eq13 weights modal objectives; Eq14 names MAE but shows a norm with no count denominator. Equal lambda is explicit; modal mean implementation is not disclosed.',
            'real_gradients':'g_m=grad_theta(M_m); grad L0=(d_t g_t+0.5 d_v g_v)/D; grad L1=(d_t g_t+d_v g_v)/D; grad L2=(g_t+g_v)/2.',
        },
        'normalization_of_samples':'Author makes an AdamW update per sample, batch1; dataset totals do not determine actual per-sample weights or gradient cosines.',
        'optimizer_caveat':'With fixed positive common scale and epsilon=0 AdamW data update is invariant; nonzero epsilon, rounding, clipping, per-step scaling variation and mixed-modal direction changes break this statement. This is not a learned-scale gradient-ratio estimate.',
        'minimal_next_diagnostic': {
            'state':'prepared protocol only; no GPU job launched',
            'fixed':'Author W4A8 global per-token, original initialization, vision coefficient comparison only, BF16 train path, same cache SHA and seed2; no optimizer step or CMC rebuild.',
            'cache_sha256':'ae7db6a9abae5b97d0150cf1dd28ed157ce39d6a3a7bfcdb36845188c084c48e',
            'scope':'Layer0, first8 cached images in original order. Optional layer16 requires original teacher and propagated quantized inputs, not substituting arbitrary hidden states.',
            'compute':'One shared qout per sample; autograd.grad(M_t, trainable_scales, retain_graph=True), then grad(M_v, same parameters). Recombine all three formulas in FP32, on exact same graph and mask. No re-forward for each loss.',
            'record':['d_t,d_v,E_t,E_v,M_t,M_v','all parameter names and original initial-scale SHA','finite fraction and norm of g_t,g_v for text and vision parameter groups separately','cosine/dot between modal gradients and between L0/L1/L2 recombinations','each combined norm and norm-matched cosine','zero gradient/abs-zero residual fractions','one-step fresh-Adam update from identical state on cloned small scale tensors at lr0.05, wd0, actual eps; cosine/relative distance only, no checkpoint saved'],
            'decision':'If L1 vs L2 is nearly identical in actual Adam updates, deprioritize full training. If distinct across multiple fixed samples, test the single normalization change at 128x2 with fresh own CMC and unchanged evaluation; call it a normalization ablation, not the recovered author recipe.',
            'runtime':'Expected minutes for layer0x8 after model load; measure actual sample speed before any larger run.'
        },
        'existing_W4A8_full_scores': {'paper_table1_textvqa':69.2,'public_half_textvqa':53.834,'joint_equal_textvqa':66.382,'equal_gain':12.548,'equal_gap_to_paper':2.818,'public_half_ocrbench':72.0,'joint_equal_ocrbench':72.2},
    }
    (HERE/'loss-normalization-diagnostic.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'vision_over_text':v/t,'reweight':report['modal_mean_vs_joint_equal_per_output_coordinate_reweighting'],'finite_diff':finite_diff},ensure_ascii=False))


if __name__ == '__main__':
    main()
