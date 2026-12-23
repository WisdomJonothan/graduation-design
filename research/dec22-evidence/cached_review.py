"""Compare fixed-teacher-prefix paths; count early stop and word changes separately."""
from review_next import P,json,os,load,sys,time,EOS,readrows,orig
from collections import Counter
from verify_prefix_replay import audit
from statistics import mean
arms={'splitbf':'splitbf','bf':'bf','mas':'bf','mas2':'bf','split':'splitbf'}
def match(a,b):
    return a==b or (a in EOS and b in EOS)
def rows(d,k):
    raw=[json.loads(line) for line in (P(d,k)/'positions.jsonl').read_text().splitlines()]
    m=load(P(d,k,'done.json'))
    x={(r['case'],r['id'],r['side']):r for r in raw}
    assert m['arm']==k and m['ref']==arms[k] and len(raw)==len(x)==m['n']==288
    assert all(len(r['steps'])==len(r['ids']) for r in raw)
    assert Counter(t[0] for t in x)=={'pilot32':32,'real':128,'small':128}
    return x
def scores(arm,case):
    if case=='real':
        data=load('real128_score.json')['answers']
        if arm=='mas2':
            v=load('real128_ablation.json')['retest22/real-base']['per_question']
        else:v={q:r['score'] for q,r in data[arm].items()}
        return {(case,i['id'],k):v[str(q)] for i in load('real/dev.json') for k,q in zip('ab',i['qids'])}
    if case=='small':
        src=orig(case,arm) if arm!='mas2' else readrows(P('retest22/small-base/rows.jsonl'))
        return {(case,i,k):int(r['ok_'+k]) for i,r in src.items() for k in 'ab'}
    return {}
def compare(ref,arm,case,teacher,new,prior):
    f=scores(ref,case);q=scores(arm,case)
    bins={};diff=Counter()
    for key,t in teacher.items():
        if key[0]!=case:continue
        y,r=new[key],prior[key]
        assert all(t[k]==y[k]==r[k] for k in ['ids','digest','ref','text'])
        status='pilot' if not f else ('down' if q[key]<f[key] else 'up' if q[key]>f[key] else 'same')
        total=Counter(samples=1)
        first=None
        for i,(tid,bf,me,old) in enumerate(zip(t['ids'],t['steps'],y['steps'],r['steps'])):
            assert bf['part']==me['part']==old['part']
            p=me['part']
            total[p+'_positions']+=1
            if not match(tid,bf['picked']):
                total[p+'_teacher_inconsistent']+=1
                continue
            total[p+'_valid']+=1
            total[p+'_tie']+=int(me['top_tie'])
            if not match(me['picked'],old['picked']):total[p+'_path_diff']+=1
            if tid in EOS:
                label='continues_at_end' if me['picked'] not in EOS else None
            elif me['picked'] in EOS:label='stops_early'
            elif me['picked']==tid:label=None
            elif me['picked_same_visible']:label='same_visible_token'
            else:label='different_token'
            if label is not None:
                total[p+'_'+label]+=1
                if first is None:first=p+'_'+label
        total['first_'+(first or 'unchanged')]=1
        for label in ['all',status]:bins.setdefault(label,Counter()).update(total)
    return bins
def report(cache):
    out={'cases':{},'audit':{},'completed':[],'failed':[]}
    for k in arms:
        if P('cached22',k+'.failed').exists():out['failed'].append(k)
        elif P('cached22',k,'done.json').exists():
            if k not in cache:cache[k]=rows('cached22',k)
            out['completed'].append(k)
    for a in ('mas','mas2','split'):
        ref=arms[a]
        if a not in cache or ref not in cache:continue
        base=rows('prefix22',a)
        out['cases'][a]={c:compare(ref,a,c,cache[ref],cache[a],base) for c in ('pilot32','small','real')}
        if a!='mas2':
            r=audit([P('cached22')],ref,a)
            out['audit'][a]={c:{'all':r[c]['all'],'new_strict_losses':r[c]['by_outcome'].get('lost',{}),'excluded':r[c]['skipped']} for c in ('small','real')}
    temp=P('cached-review-'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(out,allow_nan=False,indent=2)+chr(10))
    temp.replace('cached_status.json')
    print('complete',out['completed'],'failed',out['failed'],flush=True)
    return len(out['completed'])+len(out['failed'])<5
if __name__=='__main__':
    cache={}
    for _ in range(800):
        if not report(cache) or '--watch' not in sys.argv or P('STOP').exists():break
        time.sleep(35)
