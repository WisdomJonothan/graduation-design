from pathlib import Path

p=Path("author_eval.py").read_text()
needle='        local += json.dumps(str(ROOT / "data/ocrbench-test.parquet"))'
assert p.count(needle)==1
p=p.replace(needle,'''        import os
        import pyarrow.parquet as pq
        part=int(os.environ['DATA_PART'])
        assert part in (0,1) and limit==500
        full=pq.read_table(ROOT/'data/ocrbench-test.parquet')
        assert full.num_rows==1000
        selected=full.slice(part*500,500)
        shard=tasks/'ocr_partition.parquet'
        pq.write_table(selected,shard)
        (output/'partition_manifest.json').write_text(json.dumps({
            'original_doc_ids':list(range(part*500,(part+1)*500)),
            'part':part,'scope':'OCRBench full1000 split into two500 partitions'},indent=2))
        local += json.dumps(str(shard))''')
Path("ocr_eos_shard_eval.py").write_text(p)

p=Path("run_quant_control.py").read_text().replace('from author_eval import ROOT, evaluate_model','from ocr_eos_shard_eval import ROOT, evaluate_model')
p=p.replace('progress = adapter_module.tqdm','context={}\nprogress = adapter_module.tqdm',1)
p=p.replace('        issue = None','        context["doc_id"]=int(doc_id)\n        issue = None',1)
needle='    return evaluate_model(args.model, llm.model, label=label)'
assert p.count(needle)==1
p=p.replace(needle,'''    from quantize.int_linear import QuantLinear
    from transformers import LogitsProcessor, LogitsProcessorList
    modules=[m for m in llm.model.modules() if isinstance(m,QuantLinear)]
    assert len(modules)==252
    assert all(m.act_quantizer.n_bits==6 and m.weight_quantizer.n_bits==4 for m in modules)
    assert sum(m.Lv is not None for m in modules)==216
    bias=float(os.environ['EOS_BIAS'])
    assert bias in (0,2)
    original_generate=llm.model.generate
    def measured_generate(*a,**kw):
        eos_id=kw['eos_token_id']
        assert eos_id==151645 and kw['max_new_tokens']==128
        kw['use_cache']=True
        prompt_length=kw['input_ids'].shape[1]
        class EosBias(LogitsProcessor):
            def __call__(self,input_ids,scores):
                if bias and input_ids.shape[1]>prompt_length:
                    scores=scores.clone()
                    scores[:,eos_id]+=bias
                return scores
        kw['logits_processor']=LogitsProcessorList([EosBias()])
        value=original_generate(*a,**kw)
        generated=value[0,prompt_length:].detach().cpu().tolist()
        with (output/'token_trace.jsonl').open('a') as f:
            f.write(json.dumps({'doc_id':context['doc_id'],
                'original_doc_id':int(os.environ['DATA_PART'])*500+context['doc_id'],
                'input_ids':kw['input_ids'][0].cpu().tolist(),'output_ids':generated,
                'eos_bias':bias,'eos_id':eos_id,'use_cache':True})+'\\n')
        return value
    llm.model.generate=measured_generate
    (output/'quantization_metadata.json').write_text(json.dumps({
        'model':str(args.model),'weight_bits':4,'activation_bits':6,
        'CMC_count':216,'eos_bias':bias,'start_after_first_token':True,
        'max_new_tokens':128,'actual_decoder_attention':'sdpa'},indent=2))
    return evaluate_model(args.model, llm.model, limit=500, label=label)''')
compile(p,"run_ocr_eos.py","exec")
Path("run_ocr_eos.py").write_text(p)
