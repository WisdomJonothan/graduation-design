from pathlib import Path
p=Path('eval_eos_bias.py').read_text()
needle='        local += json.dumps([str(file) for file in files])'
assert p.count(needle)==1
p=p.replace(needle,'''        import pyarrow as pa
        import pyarrow.parquet as pq
        assert limit==32 and len(files)==3
        first48=next(pq.ParquetFile(files[0]).iter_batches(batch_size=48))
        assert first48.num_rows==48
        selected=pa.Table.from_batches([first48.slice(16,32)])
        development=ROOT/'results/eos-bias-0-20261130/samples.json'
        development_ids={row['doc']['question_id'] for row in json.loads(development.read_text())[TASK]}
        assert development_ids==set(first48.slice(0,16).column('question_id').to_pylist())
        question_ids=selected['question_id'].to_pylist()
        assert len(set(question_ids))==32 and not set(question_ids)&development_ids
        shard=tasks/'holdout.parquet'
        pq.write_table(selected,shard)
        (output/'holdout_manifest.json').write_text(json.dumps({'source_shard':str(files[0]),'original_doc_ids':list(range(16,48)),'question_ids':question_ids},indent=2))
        local += json.dumps([str(shard)])''')
p=p.replace('"eos-bias-"+os.environ','"eos-holdout-"+os.environ')
compile(p,'eval_eos_holdout.py','exec')
Path('eval_eos_holdout.py').write_text(p)
s=Path('run_eos_bias.sh').read_text().replace('eval_eos_bias.py','eval_eos_holdout.py').replace('--limit 16','--limit 32').replace('eos-bias-','eos-holdout-')
Path('run_eos_holdout.sh').write_text(s)
