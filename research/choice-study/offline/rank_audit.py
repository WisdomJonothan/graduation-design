"""Join the archived paired-photo rankings, free generations and original greedy traces.
Run locally with Python 3.10+. Uses no GPU. Writes only to this directory.
"""
from pathlib import Path
from collections import Counter
import json
import math

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1] / 'dec22-evidence'
ARMS = ('bf','mas','mas2','splitbf','split')
REF = {'bf':'bf', 'mas':'bf','mas2':'bf','split':'splitbf','splitbf':'splitbf'}
EOS = {151643, 151645}
def read(name):
    return (BASE / name).read_text(encoding='utf-8-sig')
def load(name):
    return json.loads(read(name))
def indexed(name, fields=('id',)):
    entries = list(map(json.loads, read(name).splitlines()))
    out = {tuple(r[k] for k in fields):r for r in entries}
    assert len(out) == len(entries)
    return out
def basefile(ds,arm):
    if ds=='clean':
        return f'runs/{arm}/rows.jsonl'
    if arm=='mas2':
        return f'retest22/{ds}-base/rows.jsonl'
    return f'{ds}_runs/{arm}/rows.jsonl'
def norm(s):
    return ' '.join(s.lower().split())

official = load('real128_score.json')['answers']
qpoints = {arm:{i:q['score'] for i,q in entries.items()} for arm,entries in official.items()}
qpoints['mas2'] = load('real128_ablation.json')['retest22/real-base']['per_question']
traces = {a:indexed(f'diverge22/{a}/trace.jsonl',('case','id','k')) for a in ('bf','mas','splitbf','split')}
cached = {a:indexed(f'cached22/{a}/positions.jsonl',('case','id','side')) for a in ARMS}

def tracecheck(example, arm, row, item):
    """Only original changed-answer traces have the first 32 scores. Never impute others."""
    key = item['dataset'], item['pair_id'], item['side']
    tr = traces[arm][key]
    ref = traces[REF[arm]][key]
    assert tr['matches'] and ref['matches'] and tr['raw_greedy'] and ref['raw_greedy']
    assert tr['generated'] == item['prediction'] and ref['generated'] == item['reference_prediction']
    c = cached[arm][key]
    assert c['digest']==example['inputs'][item['side']] and ref['ids']==c['ids']
    different = next(i for i,(a,b) in enumerate(zip(ref['ids'],tr['ids'])) if a!=b)
    target = ref['ids'][different]
    assert c['steps'][different]['picked']==tr['ids'][different]
    def read_score(step, tok):
        indexes, offsets = tr['top'][step], tr['gaps'][step]
        assert len(indexes)==len(offsets)==32 and max(offsets)==0 and min(offsets)<=0
        if tok not in indexes:
            return None, None
        val = offsets[indexes.index(tok)]
        return val, 1 + sum(x > val for x in offsets) # tied alternatives have equal ranks
    gap0, rank0 = read_score(different, target)
    observed = dict(first_token_index_different_from_float=different,
                    float_was_eos=target in EOS, original_float_choice_rank=rank0,
                    original_float_choice_gap=gap0)
    labels=example['ids']
    first=labels[row][0]
    alternative=labels[1-row][0]
    if first==alternative:
        observed.update(distinct_initial_tokens=False)
    else:
        good, rank=read_score(0,first)
        bad, decoy_rank=read_score(0,alternative)
        upper_bound=min(tr['gaps'][0]) if bad is None else bad
        observed.update(distinct_initial_tokens=True, target_rank=rank, foil_rank=decoy_rank,
                        target_gap=good, foil_gap_upper_bound=upper_bound,
                        verified_target_over_foil=(good is not None and good>upper_bound),
                        third_outranks_target=(good is not None and good<0 and tr['ids'][0] not in (first,alternative)))
    if item['dataset']=='small':
        j=example['changed']
        if j<=different:
            good, rank=read_score(j,labels[row][j])
            bad, decoy_rank=read_score(j,labels[1-row][j])
            observed.update(shared_path_at_changed_digit=True,changed_digit_target_rank=rank,
                            changed_digit_decoy_rank=decoy_rank,changed_digit_target_gap=good,
                            changed_digit_decoy_gap=bad,actual_choice_id=tr['ids'][j])
    return observed

def summary(rows):
    ids={z['pair_id'] for z in rows}
    count=lambda f:sum(bool(f(x)) for x in rows)
    out=dict(images=len(rows),pairs=len(ids),
             target_over_foil=count(lambda x:x['rank_correct']),
             exact=count(lambda x:x['strict']),ties=count(lambda x:x['gap']==0),
             rank_yes_exact_no=count(lambda x:x['rank_correct'] and not x['strict']),
             rank_no_exact_yes=count(lambda x:not x['rank_correct'] and x['strict']),
             new_exact_errors=count(lambda x:not x['strict'] and x['ref_strict']),
             new_exact_errors_rank_yes=count(lambda x:not x['strict'] and x['ref_strict'] and x['rank_correct']))
    if len(rows)==2*len(ids):
        firsts=[x for x in rows if x['side']=='a']
        assert len(firsts)==len(ids)
        out.update(both_rank_correct=sum(x['pair_rank'] for x in firsts),
                   both_exact=sum(x['pair_strict'] for x in firsts),
                   pair_rank_yes_exact_no=sum(x['pair_rank'] and not x['pair_strict'] for x in firsts))
    if rows and rows[0]['dataset']=='real':
        lost=[x for x in rows if x['official_drop']]
        out.update(official_drop=len(lost),
                   official_drop_rank_yes=sum(x['rank_correct'] for x in lost),
                   official_drop_rank_both_models_yes=sum(x['rank_correct'] and x['ref_rank_correct'] for x in lost),
                   official_score_when_rank_yes_exact_no=dict(Counter(str(x['score']) for x in rows if x['rank_correct'] and not x['strict'])),
                   official_zero_rank_yes=count(lambda x:x['score']==0 and x['rank_correct']),
                   official_score=round(100*sum(x['score'] for x in rows)/len(rows),4))
    else:
        out['true_digit_over_other_at_changed_position']=count(lambda x:x['digit_gap']>0)
    return out

def evaluate(ds):
    manifest=load(('cache' if ds=='clean' else ds)+'/dev.json')
    assert len(manifest)==len({x['id'] for x in manifest})==64
    source={a:indexed(basefile(ds,a)) for a in ARMS}
    assert all(len(d)==64 for d in source.values())
    totals={}
    for arm in ARMS:
        items=[]
        for e in manifest:
            key=e['id']
            pred=source[arm][(key,)]
            ref=source[REF[arm]][(key,)]
            assert pred['inputs']==ref['inputs']==e['inputs']
            assert pred['sign']==(pred['d_a']>0>pred['d_b'])
            assert pred['pair']==(pred['ok_a'] and pred['ok_b'])
            for i,side in enumerate('ab'):
                alt='ab'[1-i]
                y=pred['pred_'+side]
                gap=pred['d_'+side]*(1-2*i)
                refgap=ref['d_'+side]*(1-2*i)
                assert math.isfinite(gap) and math.isfinite(refgap)
                a,b=e['ids']
                row=dict(dataset=ds,pair_id=key,side=side,
                         target=e[side],foil=e[alt],prediction=y,reference_prediction=ref['pred_'+side],
                         strict=pred['ok_'+side],ref_strict=ref['ok_'+side],gap=gap,
                         pair_rank=pred['sign'],pair_strict=pred['pair'],rank_correct=gap>0,ref_rank_correct=refgap>0,
                         equal_tokens=len(a)==len(b),same_first=a[0]==b[0])
                if ds=='real':
                    qid=str(e['qids'][i])
                    assert (norm(y) in e['accepted'][i])==row['strict']
                    assert e[side] in e['accepted'][i] and e[alt] not in e['accepted'][i]
                    if arm!='mas2':
                        assert official[arm][qid]['pred']==y and official[arm][qid]['strict']==row['strict']
                    score=qpoints[arm][qid]
                    bfscore=qpoints[REF[arm]][qid]
                    row.update(question=norm(e['question']),question_id=qid,score=score,ref_score=bfscore,official_drop=score<bfscore)
                    if arm in ('mas','split') and y!=row['reference_prediction']:
                        row['first_step']=tracecheck(e,arm,i,row)
                else:
                    assert (y==e[side])==row['strict']
                    assert len(a)==len(b) and [j for j,(v,w) in enumerate(zip(a,b)) if v!=w]==[e['changed']]
                    row.update(changed=e['changed'],digit_gap=(1-2*i)*pred['m_'+side])
                    if ds=='small':
                        t=cached[arm][('small',key,side)]
                        assert t['digest']==e['inputs'][side] and t['ids'][:-1]==e['ids'][i] and t['ids'][-1] in EOS
                        diffs=[j for j,(v,s) in enumerate(zip(t['ids'],t['steps'])) if v!=s['picked']]
                        assert (not diffs)==row['strict']
                        j=e['changed']
                        row['cached_target_digit_best']=t['steps'][j]['picked']==t['ids'][j]
                        if diffs:
                            m=diffs[0]
                            pos='end' if m==len(a) else 'before' if m<j else 'after' if m>j else 'at_change'
                            row.update(first_wrong=m,when=pos,top_tie=t['steps'][m]['top_tie'])
                            if arm in ('mas','split'):
                                row['first_step']=tracecheck(e,arm,i,row)
                                assert row['first_step']['first_token_index_different_from_float']==m
                items.append(row)
        report={'all':summary(items)}
        if ds=='real':
            assert len(set(z['question_id'] for z in items))==128
            report.update(equal_length=summary([z for z in items if z['equal_tokens']]),
                          unequal_length=summary([z for z in items if not z['equal_tokens']]),
                          equal_length_different_first=summary([z for z in items if z['equal_tokens'] and not z['same_first']]))
            if arm in ('mas','split'):
                failures=[x['first_step'] for x in items if x['official_drop']]
                v=[x for x in failures if x['distinct_initial_tokens']]
                report['first_token_on_official_drop']=dict(
                    different_first=len(v),
                    target_over_foil=sum(x['verified_target_over_foil'] for x in v),
                    foil_not_recorded_in_top32=sum(x['foil_rank'] is None for x in v),
                    third_outranks_target=sum(x['third_outranks_target'] for x in v),
                    float_eos_at_first_difference=sum(x['float_was_eos'] for x in failures))
                changed=[x for x in items if 'first_step' in x]
                audit={}
                for group,keep in [('all',lambda x:True),('lower',lambda x:x['score']<x['ref_score']),('equal',lambda x:x['score']==x['ref_score']),('higher',lambda x:x['score']>x['ref_score'])]:
                    selected=[x['first_step'] for x in changed if keep(x) and x['first_step']['distinct_initial_tokens']]
                    audit[group]=dict(changed_answers=sum(keep(x) for x in changed),different_initial=len(selected),
                                      decoy_outside_recorded_32=sum(x['foil_rank'] is None for x in selected),
                                      third_outranks_target=sum(x['third_outranks_target'] for x in selected),
                                      target_outside_recorded_32=sum(x['target_rank'] is None for x in selected))
                report['first_token_on_changed_controls']=audit
            report['dropped_questions']=[x for x in items if x['official_drop']]
        elif ds=='small':
            report['first_wrong_by_position']=dict(Counter(x['when'] for x in items if not x['strict']))
            report['changed_digit_wins_full_vocab_with_target_prefix']=sum(x['cached_target_digit_best'] for x in items)
            report['wrong_images']=[x for x in items if not x['strict']]
        totals[arm]=report
    return totals

if __name__=='__main__':
    out={ds:evaluate(ds) for ds in ('clean','small','real')}
    for ds,groups in out.items():
        for arm,d in groups.items():
            r=d['all']
            print(ds,arm,r['target_over_foil'],r['exact'],r['rank_yes_exact_no'],
                  d.get('first_wrong_by_position',{}),d.get('changed_digit_wins_full_vocab_with_target_prefix',''),
                  d.get('first_token_on_official_drop',{}))
    (OUT/'rank_audit.json').write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')

