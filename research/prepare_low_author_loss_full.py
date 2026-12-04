"""Freeze the missing low-budget, same-A4-calibration loss control."""
from pathlib import Path
import copy
import shutil
import sys
import time


def main():
    w=Path(__file__).resolve().parent;b=w.parent;project=Path('/homeC/wujiaheng/masquant-repro')
    sys.path.insert(0,str(b/'masquant-train-modal64-20261204'))
    from factorial_common import read,digest,save,verify_training
    cal=b/'masquant-train-modal64-20261204';high=b/'masquant-author-loss-modal-full-20261204';candidate=b/'masquant-normalized-modal-low-full-20261204'
    profile,reg,trained=verify_training(cal,project);bank=read(cal/'factorial-cmc-done.json');pilot=read(cal/'pilot-r005/factorial-eval-done.json');known=read(candidate/'full-results.json')
    assert profile['loss']=='author_half' and profile['order']=='modal' and profile['activation_bits']==4 and pilot['verified'] and pilot['rank_ratio']==.05 and known['verified']
    assert digest(Path(bank['cmc']))==bank['cmc_sha256'] and bank['scales_sha256']==trained['checkpoint_sha256']
    assert not (w/'registered.json').exists();(w/'fit').mkdir();(w/'plans').mkdir();(w/'tmp').mkdir(exist_ok=True)
    spec=copy.deepcopy(read(candidate/'registered.json'));asset=read(high/'registered.json')
    mapping=w/'fixed-order-bound.pt';shutil.copyfile(asset['mapping'],mapping);assert digest(mapping)==asset['mapping_sha256']
    save(w/'fit/widths.json',read(high/'fit/widths.json'))
    for name,part in spec['parts'].items():
        if part['dataset']=='textvqa':
            target=w/'plans'/(name+'.json');shutil.copyfile(part['plan'],target);part['plan']=str(target)
    spec.update(scope='Full low-CMC author-loss versus normalized-loss explanatory ablation, same A4 calibration and grouping',registered_at=time.strftime('%F %T'),calibration_stage=str(cal),profile=profile,
                scales=trained['checkpoint'],smoothing_sha256=trained['checkpoint_sha256'],cmc=bank['cmc'],cmc_sha256=bank['cmc_sha256'],mapping=str(mapping),mapping_sha256=asset['mapping_sha256'],
                pilot_score_percent=pilot['official_score_percent'],comparison_candidate_work=str(candidate),candidate_registered_sha256=digest(candidate/'registered.json'),
                selection_timing='Registered after normalized low full62.976/67.8 and author-loss high full62.032/69.9 were observed; author-loss low12858.984375 was known, its full answers not generated',
                rationale='Separate the loss effect at low CMC storage; previous low comparison changed both A8-to-A4 calibration and loss. Preserve both task outcomes.',
                frozen_reference={'rank_ratio':.05,'cmc_bf16_bytes':262545408,'textvqa_full_percent':62.976,'ocrbench_full_percent':67.8},
                primary_comparison='Normalized minus author loss at low CMC storage, TextVQA5000 primary and OCRBench1000 secondary; paired image clusters,20000 bootstrap,seed20261204; report95% and family2 corrected97.5% intervals',
                expected_cmc_bf16_bytes=262545408,harness_sha256=read(w/'harness-derivation.json'))
    save(w/'registered.json',spec);print(w/'registered.json',flush=True)


if __name__=='__main__':main()
