"""Freeze the normalized low-CMC full-task validation before generating answers."""
from pathlib import Path
import copy
import json
import shutil
import sys
import time


def main():
    work=Path(__file__).resolve().parent;parent=work.parent
    sys.path.insert(0,str(parent/'masquant-normalized-modal64-a4-20261204'))
    from factorial_common import read,digest,save,verify_training
    project=Path('/homeC/wujiaheng/masquant-repro');cal=parent/'masquant-normalized-modal64-a4-20261204';high=parent/'masquant-normalized-modal-full-20261204'
    profile,reg,trained=verify_training(cal,project);pilot=read(cal/'pilot-r005/factorial-eval-done.json');doc=read(parent/'masquant-normalized-docvqa-20261204/docvqa-paired.json')
    assert pilot['verified'] and pilot['rank_ratio']==.05 and pilot['cmc_bf16_bytes']==262545408 and doc['verified']
    spec=copy.deepcopy(read(high/'registered.json'));assert spec['smoothing_sha256']==trained['checkpoint_sha256']==pilot['smoothing_sha256']
    assert not (work/'registered.json').exists();(work/'fit').mkdir();(work/'plans').mkdir();(work/'tmp').mkdir(exist_ok=True)
    # Reuse the same binding and permutation bytes; rank truncation changes only CMC columns/rows.
    spec['mapping']=str(work/'fixed-order-bound.pt');shutil.copyfile(high/'fixed-order-bound.pt',spec['mapping']);assert digest(Path(spec['mapping']))==spec['mapping_sha256']
    fit=read(high/'fit/widths.json');save(work/'fit/widths.json',fit)
    for name,part in spec['parts'].items():
        if part['dataset']=='textvqa':
            destination=work/'plans'/(name+'.json');shutil.copyfile(part['plan'],destination);part['plan']=str(destination)
        elif part['dataset']=='ocrbench':part['cap_mib']=22500
    spec.update(scope='Full low-budget characterization after the frozen fresh DocVQA secondary contrast; no candidate refit',rank_ratio=.05,
                registered_at=time.strftime('%F %T'),pilot_score_percent=pilot['official_score_percent'],expected_cmc_bf16_bytes=262545408,
                fixed_pilot_directory='pilot-r005',selection_timing='Registered after high-budget full TextVQA63.912/OCR68.4 and all four fresh DocVQA arms were observed; low-budget TextVQA12864.765625 versus legacy65.78125 was already known',
                rationale='Fresh DocVQA low-budget gain5.607890pp with95CI[.915532,10.350111] motivates full-task generalization check; reused TextVQA pilot did not improve. Report both tasks regardless of result.',
                frozen_reference={'rank_ratio':.05,'cmc_bf16_bytes':262545408,'textvqa_full_percent':59.852,'ocrbench_full_percent':63.9},
                primary_comparison='Normalized low versus legacy uniform low, TextVQA5000, paired image-cluster bootstrap20000 seed20261204; OCRBench1000 secondary. Report95% and Bonferroni two-contrast97.5% intervals; do not add the high-budget gain.',
                docvqa_paired_sha256=digest(parent/'masquant-normalized-docvqa-20261204/docvqa-paired.json'),harness_sha256=read(work/'harness-derivation.json'))
    save(work/'registered.json',spec);print(str(work/'registered.json'),flush=True)


if __name__=='__main__':main()
