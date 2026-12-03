from pathlib import Path
for label in ('bf16','a4','noact'):
    p=Path(f'eval_decode_{label}.py').read_text().replace('decode-control-', 'fixed-prefix-').replace('-20261119','-20261130')
    a=p.index('    generate=model.generate')
    b=p.index('    model.generate=trace_generate',a)
    p=p[:a]+'''    import hashlib
    from transformers import LogitsProcessor, LogitsProcessorList
    baseline=ROOT/'results/decode-control-bf16-cache1-20261119'
    traces=[json.loads(line) for line in (baseline/'token_trace.jsonl').read_text().splitlines()]
    docs=[json.loads(line)['doc_id'] for line in (baseline/'predictions.jsonl').read_text().splitlines()]
    refs=dict(zip(docs,traces))
    generate=model.generate
    doc_id=None
    def trace_generate(*a,**kw):
        ref=refs[doc_id]
        assert kw['input_ids'][0].cpu().tolist()==ref['input_ids']
        target=ref['output_ids']
        assert ref['eos_positions']==[len(target)-1]
        prompt_len=kw['input_ids'].shape[1]
        eos_ids=ref['generation_config']['eos_token_id']
        eos_ids=[eos_ids] if isinstance(eos_ids,int) else eos_ids
        rows=[]
        class TraceAndForce(LogitsProcessor):
            def __call__(self,input_ids,scores):
                i=input_ids.shape[1]-prompt_len
                assert i==len(rows) and i < len(target)
                assert input_ids[0,prompt_len:].tolist()==target[:i]
                logits=scores[0].float()
                reference=logits[target[i]]
                end=logits[eos_ids].max()
                assert torch.isfinite(reference) and torch.isfinite(end)
                rows.append({'pos':i,'ref':target[i],'top':int(logits.argmax()),'ref_rank':1+int((logits>reference).sum()),'eos_rank':1+int((logits>end).sum()),'eos_margin':float(end-logits.max())})
                forced=torch.full_like(scores,float('-inf'))
                forced[:,target[i]]=0
                return forced
        kw['use_cache']=enabled
        kw['max_new_tokens']=len(target)
        kw['logits_processor']=LogitsProcessorList([TraceAndForce()])
        pixels=kw['pixel_values'].detach().float().cpu().contiguous()
        value=generate(*a,**kw)
        assert value[0,prompt_len:].tolist()==target and len(rows)==len(target)
        with (output/'fixed_prefix.jsonl').open('a') as f:
            f.write(json.dumps({'doc_id':doc_id,'pixel_sha256':hashlib.sha256(pixels.numpy().tobytes()).hexdigest(),'steps':rows})+'\\n')
        return value
'''+p[b:]
    p=p.replace('    def generate_until(self, requests):','    def generate_until(self, requests):\n        nonlocal doc_id')
    p=p.replace('    result["execution"]','    result["diagnostic_scope"] = "Forced reference tokens; evaluator score is not model accuracy."\n    result["execution"]')
    compile(p,label,'exec')
    Path(f'eval_fixed_{label}.py').write_text(p)
    s=Path(f'run_decode_{label}.sh').read_text().replace(f'eval_decode_{label}.py',f'eval_fixed_{label}.py').replace('-20261119','-20261130').replace('decode-', 'fixed-prefix-')
    Path(f'run_fixed_{label}.sh').write_text(s)
