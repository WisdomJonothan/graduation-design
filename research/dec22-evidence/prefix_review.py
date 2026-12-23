"""Paired decision metrics with a strictly matched teacher prefix; no fitting or selection."""
from review_next import os,P,sys,json,time,load,orig,readrows,EOS
from statistics import mean
from collections import Counter
arms=['bf','splitbf','mas','mas2','split']
def traces(a):
    p=P('prefix22',a)
    if not (p/'done.json').exists():return None
    raw=[json.loads(x) for x in (p/'positions.jsonl').read_text().splitlines()]
    d={(x['case'],x['id'],x['side']):x for x in raw}
    assert len(d)==len(raw)==load(p/'done.json')['n']==288
    assert Counter(t[0] for t in d)==dict(pilot32=32,small=128,real=128)
    assert all(len(v['steps'])==len(v['ids'])>0 and (v['ids'][-1] in EOS)==v['natural_end'] for v in raw)
    return d
def rate(values):
    return dict(n=len(values),count=sum(values),pct=round(mean(values)*100,3) if values else None)
def decisions(items):
    by_step={}
    for pos in ('start','middle','end'):
        valid=[];seen=0;cases=0
        for key,t,q in items:
            pairs=[]
            for target,a,b in zip(t['ids'],t['steps'],q['steps']):
                if a['part']!=pos:continue
                seen+=1
                teacher_consistent=a['picked']==target or (target in EOS and a['picked'] in EOS)
                if teacher_consistent:pairs.append((target,a,b))
            cases+=bool(pairs)
            valid.extend(pairs)
        m=dict(positions=seen,consistent=len(valid),examples=cases)
        if pos=='end':
            m['continues']=rate([b['picked'] not in EOS for y,a,b in valid])
            m['strictly_prefers_more']=rate([b['stop_gap']<0 for y,a,b in valid])
            m['tied']=rate([b['stop_gap']==0 for y,a,b in valid])
        else:
            m['premature_stop']=rate([b['picked'] in EOS for y,a,b in valid])
            m['changed_word_excluding_eos']=rate([b['best_word']!=y for y,a,b in valid])
            m['changed_word_after_casefold']=rate([b['best_word']!=y and not b['word_same_visible'] for y,a,b in valid])
            m['strictly_prefers_other_word']=rate([b['word_gap']<0 for y,a,b in valid])
        m['average_stop_margin_shift']=round(mean(b['stop_gap']-a['stop_gap'] for y,a,b in valid),4) if valid else None
        by_step[pos]=m
    return dict(n=len(items),capped=sum(not t['natural_end'] for key,t,q in items),positions=by_step)
def summary(case,ref,arm,x,y):
    assert x.keys()==y.keys()
    rows=[(z,x[z],y[z]) for z in x if z[0]==case]
    for _,t,q in rows:
        assert all(t[s]==q[s] for s in ('ids','text','digest','ref','natural_end')) and t['ref']==ref
        assert all(a['part']==b['part'] for a,b in zip(t['steps'],q['steps']))
    report={'all':decisions(rows)}
    if case=='pilot32':return report
    f=orig(case,ref)
    if arm=='mas2':
        d=P('retest22',case+'-base')
        if not (d/'done.json').exists():return report
        b=readrows(d/'rows.jsonl')
    else:b=orig(case,arm)
    groups={};miss=0
    for z,t,q in rows:
        _,idx,k=z
        assert t['digest']==f[idx]['inputs'][k]==b[idx]['inputs'][k]
        if t['text']!=f[idx]['pred_'+k]:
            miss+=1;continue
        status={(True,False):'lost',(True,True):'kept',(False,True):'gained',(False,False):'both_wrong'}[f[idx]['ok_'+k],b[idx]['ok_'+k]]
        groups.setdefault(status,[]).append((z,t,q))
    report.update(not_reproduced=miss,by_outcome={k:decisions(v) for k,v in groups.items()})
    return report
def main():
    data={k:traces(k) for k in arms}
    done=[k for k,x in data.items() if x is not None]
    failed=[k for k in arms if P('prefix22',k+'.failed').exists()]
    res=dict(completed=done,failed=failed,results={})
    for arm,ref in [('mas','bf'),('mas2','bf'),('split','splitbf')]:
        if arm in done and ref in done:
            res['results'][arm]={case:summary(case,ref,arm,data[ref],data[arm]) for case in ('pilot32','small','real')}
    temp=P('prefix-status-'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(res,indent=2,allow_nan=False)+chr(10),encoding='utf8')
    temp.replace('prefix_status.json')
    print('complete',done,'failed',failed,flush=True)
    return len(done)+len(failed)<5
if __name__=='__main__':
    for _ in range(720):
        if not main() or '--watch' not in sys.argv or P('STOP').exists():break
        time.sleep(45)
