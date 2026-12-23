"""Read complete image-pair scans and first-token changes. No model needed."""
import json, time, sys, os
from pathlib import Path as P
from collections import Counter
from statistics import mean
os.chdir(P(__file__).resolve().parent)
EOS={151643,151645}
def load(p):
    return json.loads(P(p).read_text(encoding='utf-8-sig'))
def readrows(p, trace=False):
    a=[json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines()]
    d={(r['case'],r['id'],r['k']) if trace else r['id']:r for r in a}
    assert len(a)==len(d)
    return d
def orig(case,arm):
    return readrows(P(case+'_runs',arm,'rows.jsonl'))
def scan(case,j,folder):
    done=load(folder/'done.json')
    assert (done['arm'],done['layer'],done['all']['n'])==('mas',j,64)
    a,b,c=orig(case,'bf'),orig(case,'mas'),readrows(folder/'rows.jsonl')
    assert a.keys()==b.keys()==c.keys() and len(c)==64
    assert all(a[i]['inputs']==b[i]['inputs']==c[i]['inputs'] for i in a)
    def good(d):
        return {i for i in a if d[i]['pair']}
    def dist(d):
        return round(mean(abs(d[i]['D']-a[i]['D']) for i in a),5)
    f,q,s=map(good,(a,b,c))
    assert len(s)==round(done['all']['pair']*.64)
    t=dict(before=len(q),after=len(s),recovered=sorted(s-q),new_losses=sorted(q-s),
           recovered_BF_correct=len((s-q)&f),net=len(s)-len(q),
           sign=sum(v['sign'] for v in c.values()),D_error_before=dist(b),D_error_after=dist(c),
           seconds=round(done['seconds'],2))
    if case=='small':
        t.update(flips_before=sum(v['flip'] for v in b.values()),flips_after=sum(v['flip'] for v in c.values()))
    return t
def rank(row,t,token):
    options=row['top'][t]
    if token not in options:return None
    j=options.index(token)
    return {'top32_index_1based':j+1,'below_chosen':-row['gaps'][t][j]}
def compare(x,y):
    if not (x['matches'] and y['matches']):return {'type':'replay_changed'}
    if not (x['raw_greedy'] and y['raw_greedy']):return {'type':'not_raw_greedy'}
    left=x['ids'];right=y['ids']
    for t,(a,b) in enumerate(zip(left,right)):
        if a==b:continue
        if a in EOS:kind='continued_after_bf_stop'
        elif b in EOS:kind='stopped_before_bf'
        elif not t:kind='first_token'
        elif b==right[t-1]:kind='later_same_as_previous'
        else:kind='later_other'
        return dict(type=kind,index0=t,bf_choice_in_quant=rank(y,t,a),
                    quant_choice_in_bf=rank(x,t,b),bf_id=a,quant_id=b)
    return {'type':'no_shared_position_difference'}
def replay(ref,arm):
    l,r=[readrows(P('diverge22',k,'trace.jsonl'),True) for k in (ref,arm)]
    output={}
    assert l.keys()==r.keys()
    for k,dd in [(ref,l),(arm,r)]:
        m=load(P('diverge22',k,'done.json'))
        assert (m['arm'],m['n'],m['identical'])==(k,len(dd),sum(v['matches'] for v in dd.values()))
    expected=set()
    for case in ('small','real'):
        f,q=orig(case,ref),orig(case,arm)
        assert len(f)==len(q)==64 and f.keys()==q.keys()
        details=[];counts={}
        for i in f:
            assert f[i]['inputs']==q[i]['inputs']
            for s in 'ab':
                x,y=f[i]['pred_'+s],q[i]['pred_'+s]
                if x==y:continue
                key=(case,i,s);expected.add(key)
                for d in (l,r):
                    assert (d[key]['before'],d[key]['after'])==(x,y)
                u,v=f[i]['ok_'+s],q[i]['ok_'+s]
                category='lost' if u and not v else 'gained' if v and not u else 'same_score'
                record=compare(l[key],r[key])
                counts.setdefault(category,Counter())[record['type']]+=1
                details.append(dict(id=i,side=s,category=category,before=x,after=y,**record))
        output[case]=dict(counts=counts,details=details)
    assert expected==set(l)
    return output
def main():
    scans=[(c,j,c+'-L'+str(j)) for c,j in load('scan_jobs.json')]
    arms=['bf','mas','splitbf','split']
    tasks=[('scan22',k) for c,j,k in scans]+[('diverge22',k) for k in arms]
    result=dict(finished=[],failed=[],pending=[],scan={},replay={})
    for group,k in tasks:
        state='failed' if P(group,k+'.failed').exists() else 'finished' if P(group,k,'done.json').exists() else 'pending'
        result[state].append(k)
    for c,j,k in scans:
        if k in result['finished']:result['scan'][k]=scan(c,j,P('scan22',k))
    for ref,arm in [('bf','mas'),('splitbf','split')]:
        if {ref,arm}.issubset(result['finished']):result['replay'][arm]=replay(ref,arm)
    tmp=P('next-status.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+chr(10),encoding='utf8')
    tmp.replace('next_status.json')
    print('finished',len(result['finished']),'failed',result['failed'],'left',len(result['pending']),flush=True)
    return bool(result['pending'])
if __name__=='__main__':
    for _ in range(1440):
        if not main() or '--watch' not in sys.argv or P('STOP').exists():break
        time.sleep(30)

