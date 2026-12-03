from pathlib import Path
p=Path('eval_eos_holdout.py').read_text()
start=p.index('        assert limit==32')
end=p.index('        local += json.dumps([str(shard)])',start)
p=p[:start]+'''        import random
        from bisect import bisect_left
        assert limit==128 and len(files)==3
        readers=[pq.ParquetFile(path) for path in files]
        total=sum(reader.metadata.num_rows for reader in readers)
        assert total==5000
        indices=sorted(random.Random(20261130).sample(range(1200,total),128))
        batches=[]
        offset=0
        for reader in readers:
            for group in range(reader.num_row_groups):
                end=offset+reader.metadata.row_group(group).num_rows
                take=indices[bisect_left(indices,offset):bisect_left(indices,end)]
                if take:
                    batch=reader.read_row_group(group)
                    batches.append(batch.take(pa.array([i-offset for i in take],type=pa.int64())))
                offset=end
        selected=pa.concat_tables(batches)
        assert offset==total and selected.num_rows==len(indices)
        question_ids=selected['question_id'].to_pylist()
        prior=json.loads((ROOT/'results/eos-holdout-0-20261130/holdout_manifest.json').read_text())
        assert len(set(question_ids))==128 and not set(question_ids)&set(prior['question_ids'])
        shard=tasks/'holdout.parquet'
        pq.write_table(selected,shard)
        (output/'holdout_manifest.json').write_text(json.dumps({'source_shards':[str(path) for path in files],'seed':20261130,'original_doc_ids':indices,'question_ids':question_ids},indent=2))
'''+p[end:]
p=p.replace('"eos-holdout-"+os.environ','"eos-random128-"+os.environ')
compile(p,'eval_eos_random128.py','exec')
Path('eval_eos_random128.py').write_text(p)
s=Path('run_eos_holdout.sh').read_text().replace('eval_eos_holdout.py','eval_eos_random128.py').replace('--limit 32','--limit 128').replace('eos-holdout-','eos-random128-').replace('CUDA_VISIBLE_DEVICES=0','CUDA_VISIBLE_DEVICES="${REPRO_GPU:?}"')
Path('run_eos_random128.sh').write_text(s)
p=Path('audit_eos_holdout.py').read_text().replace('eos-holdout-','eos-random128-').replace('==32\n    assert all','==128\n    assert all',1)
p=p.replace("assert manifests[0]['original_doc_ids']==list(range(16,48))","import random\nassert manifests[0]['original_doc_ids']==sorted(random.Random(20261130).sample(range(1200,5000),128))")
p=p.replace("'original_doc_id':16+i","'original_doc_id':manifests[0]['original_doc_ids'][i]").replace('this consecutive batch','this fixed random batch')
compile(p,'audit_eos_random128.py','exec')
Path('audit_eos_random128.py').write_text(p)
