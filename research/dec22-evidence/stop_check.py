"""CPU-only follow-up to replay. Compare visible answer prefixes, not just the case of the first token."""
from review_next import P,load,readrows,EOS,json,Counter,sys,time
from tokenizers import Tokenizer
tok=Tokenizer.from_file('/homeC/wujiaheng/masquant-repro/models/Qwen2.5-VL-3B-Instruct/tokenizer.json')
def norm(s):
    return ' '.join(s.lower().split())
def classify(a,b):
    if not (a['matches'] and b['matches'] and a['raw_greedy'] and b['raw_greedy']):return dict(kind='inconsistent')
    target=norm(a['generated'])
    if not target or not norm(b['generated']).startswith(target) or norm(b['generated'])==target:return dict(kind='other')
    if a['ids'][-1] not in EOS:return dict(kind='bf_length_limit')
    ids=b['ids']
    loc=[i for i in range(1,len(ids)) if norm(tok.decode(ids[:i],skip_special_tokens=True))==target and ids[i] not in EOS]
    if not loc:return dict(kind='inside_token')
    j=loc[0]
    end=[v for t,v in zip(b['top'][j],b['gaps'][j]) if t in EOS]
    close=min([-v for v in end],default=None)
    return dict(kind='same_token_prefix' if ids[:j]==a['ids'][:-1] else 'same_text_only',
                quant_position=j,stop_gap=close,tied=close==0 if end else None,
                ahead_of_stop=sum(g>max(end) for g in b['gaps'][j]) if end else None)
def main():
    out={}
    for ref,k in [('bf','mas'),('splitbf','split')]:
        if not all(P('diverge22',arm,'done.json').exists() for arm in [ref,k]):continue
        a,b=[readrows(P('diverge22',arm,'trace.jsonl'),True) for arm in (ref,k)]
        assert a.keys()==b.keys()
        out[k]={}
        for case in ('small','real'):
            details=[dict(id=i[1],side=i[2],before=a[i]['before'],after=b[i]['after'],**classify(a[i],b[i]))
                     for i in a if i[0]==case and a[i]['ref_correct'] and not a[i]['quant_correct']]
            out[k][case]=dict(counts=Counter(r['kind'] for r in details),details=details)
            print(k,case,out[k][case]['counts'],flush=True)
    tmp=P('stop_check.tmp')
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+chr(10))
    tmp.replace('stop_check.json')
    return len(out)==2
if __name__=='__main__':
    for i in range(150):
        if main() or '--watch' not in sys.argv or P('STOP').exists():break
        time.sleep(20)
