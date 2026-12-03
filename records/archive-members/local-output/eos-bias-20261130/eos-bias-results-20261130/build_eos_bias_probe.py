from pathlib import Path
p=Path('eval_decode_noact.py').read_text()
p=p.replace('    generate=model.generate','''    from transformers import LogitsProcessor, LogitsProcessorList
    bias=float(os.environ['EOS_BIAS'])
    generate=model.generate''',1)
p=p.replace("        kw['use_cache']=enabled","""        kw['use_cache']=enabled
        prompt_length=kw['input_ids'].shape[1]
        eos_id=kw['eos_token_id']
        assert eos_id==151645 and enabled and kw['max_new_tokens']==32
        class EosBias(LogitsProcessor):
            def __call__(self,input_ids,scores):
                if bias and input_ids.shape[1]>prompt_length:
                    scores=scores.clone()
                    scores[:,eos_id]+=bias
                return scores
        kw['logits_processor']=LogitsProcessorList([EosBias()])""",1)
p=p.replace("eos=cfg.get('eos_token_id');eos=[eos] if isinstance(eos,int) else (eos or [])","eos=[eos_id]")
p=p.replace("'use_cache':enabled,'input_ids'", "'use_cache':enabled,'eos_bias':bias,'effective_eos_id':eos_id,'input_ids'")
p=p.replace('"decode-control-noact-cache"+os.environ[\'DECODE_CACHE\']+"-20261119"','"eos-bias-"+os.environ[\'EOS_BIAS\']+"-20261130"')
assert 'eos-bias-' in p and 'decode-control-noact' not in p
compile(p,'eval_eos_bias.py','exec')
Path('eval_eos_bias.py').write_text(p)
s=Path('run_decode_noact.sh').read_text().replace('eval_decode_noact.py','eval_eos_bias.py').replace('decode-noact-cache${DECODE_CACHE}-inference-20261119','eos-bias-${EOS_BIAS}-inference-20261130')
Path('run_eos_bias.sh').write_text(s)
