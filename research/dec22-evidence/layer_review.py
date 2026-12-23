"""Summarize paired and individual changes on both calibration draws."""
from review_next import P,load,readrows,orig,sys,os,time,json
def result(d,arm,layer):
    if not (d/'done.json').exists():return None
    meta=load(d/'done.json')
    assert meta['arm']==arm and meta['layer']==layer and meta['all']['n']==64
    ans=readrows(d/'rows.jsonl')
    assert len(ans)==64 and sum(r['pair'] for r in ans.values())==round(meta['all']['pair']*.64)
    return ans
def same(a,b):
    assert a.keys()==b.keys() and all(a[i]['inputs']==b[i]['inputs'] for i in a)
def good(x,mode):
    if mode=='pairs':return {i for i,v in x.items() if v['pair']}
    return {i+'.'+k for i,v in x.items() for k in 'ab' if v['ok_'+k]}
def compare(x,y):
    return dict(before=len(x),after=len(y),rescued=sorted(y-x),lost=sorted(x-y),delta=len(y)-len(x))
def main():
    official=load('real128_ablation.json') if P('real128_ablation.json').exists() else {}
    results={};ready=0;both={}
    for case in ('real','small'):
        for draw in (1,2):
            arm='mas' if draw==1 else 'mas2'
            group='scan22' if draw==1 else 'retest22'
            d=results[case+str(draw)]={}
            a=orig(case,'mas') if draw==1 else result(P(group,case+'-base'),arm,-1)
            if a is None:continue
            same(a,orig(case,'bf'))
            for j in ([0,6,13,20,27,35] if draw==1 else [0,35]):
                directory=P(group,case+'-L'+str(j))
                b=result(directory,arm,j)
                if b is None:continue
                same(a,b)
                t=d['L'+str(j)]={mode:compare(good(a,mode),good(b,mode)) for mode in ('images','pairs')}
                if case=='real':
                    metric=official.get(directory.as_posix())
                    if metric and 'delta' in metric:
                        assert metric['reference']==('mas' if draw==1 else 'retest22/real-base')
                        t['textvqa']={k:metric[k] for k in ('before','score','delta','improved','worse')}
                        ready+=1
                else:
                    t['background']=[sum(r['flip'] for r in v.values()) for v in (a,b)]
                    ready+=1
        for j in ['L0','L35']:
            if not all(j in results[case+k] for k in '12'):continue
            ta,tb=[results[case+k][j] for k in '12']
            a=orig(case,'mas');b=readrows(P('retest22',case+'-base','rows.jsonl'))
            summary={}
            for mode,size in [('images',128),('pairs',64)]:
                summary[mode]=dict(wrong_in_both=size-len(good(a,mode)|good(b,mode)),
                  fixed_both=sorted(set(ta[mode]['rescued'])&set(tb[mode]['rescued'])),
                  lost_both=sorted(set(ta[mode]['lost'])&set(tb[mode]['lost'])))
            both[case+j]=summary
    p=P('layer-review-'+str(os.getpid())+'.tmp')
    p.write_text(json.dumps(dict(ready=ready,results=results,repeat=both),indent=2)+chr(10),encoding='utf8')
    p.replace('layer_review.json')
    print('comparisons completed',ready,'of 16',flush=True)
    return ready<16
if __name__=='__main__':
    for _ in range(720):
        if not main() or '--watch' not in sys.argv or P('STOP').exists():break
        time.sleep(40)
