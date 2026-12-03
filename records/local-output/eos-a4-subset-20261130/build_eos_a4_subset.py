from pathlib import Path
p=Path('eval_eos_random128.py').read_text().replace('"eos-random128-"+os.environ','"eos-a4-subset-"+os.environ').replace('w4a4-all-noact-probe','w4a4-original-a4-eos')
p=p.replace('assert limit==128','assert limit==32').replace('random.Random(20261130).sample(range(1200,total),128))','random.Random(20261130).sample(range(1200,total),128))[:32]').replace('len(set(question_ids))==128','len(set(question_ids))==32')
old='''            for n,m in modules:
                m.act_quantizer.change_n_bits(16)
            assert all(m.act_quantizer.n_bits == 16 and m.weight_quantizer.n_bits == 4 for n,m in modules)'''
assert p.count(old)==1
p=p.replace(old,'            assert all(m.act_quantizer.n_bits == 4 and m.weight_quantizer.n_bits == 4 for n,m in modules)')
p=p.replace('"changed_modules":[n for n,m in modules],"activation_quantizer_bits":16,"activation_quantization_disabled":True','"changed_modules":[],"activation_quantizer_bits":4,"activation_quantization_disabled":False').replace('disable252 main activation quantizers after construction; keep original CLI abits4 weight path; diagnostic only','keep all 252 main quantizers at A4; EOS-only decoding comparison')
compile(p,'eval_eos_a4_subset.py','exec')
Path('eval_eos_a4_subset.py').write_text(p)
s=Path('run_eos_random128.sh').read_text().replace('eval_eos_random128.py','eval_eos_a4_subset.py').replace('--limit 128','--limit 32').replace('w4a4-all-noact-probe','w4a4-original-a4-eos').replace('eos-random128-','eos-a4-subset-')
Path('run_eos_a4_subset.sh').write_text(s)
p=Path('audit_eos_random128.py').read_text().replace('eos-random128-','eos-a4-subset-').replace('==128\n','==32\n',1)
p=p.replace('sample(range(1200,5000),128))','sample(range(1200,5000),128))[:32]')
p=p.replace("print(summary)","""previous=json.loads((r/'eos-random128-audit-20261130.json').read_text())
matched=previous['rows'][:32]
assert [x['question_id'] for x in rows]==[x['question_id'] for x in matched]
print('same32_noact', {k:statistics.mean(x[k] for x in matched)*100 for k in ('control_score','biased_score')})
print(summary)""")
compile(p,'audit_eos_a4_subset.py','exec')
Path('audit_eos_a4_subset.py').write_text(p)
s=Path('run_eos_random128_all.sh').read_text().replace('run_eos_random128.sh','run_eos_a4_subset.sh').replace('audit_eos_random128.py','audit_eos_a4_subset.py').replace('eos-random128-','eos-a4-subset-')
Path('run_eos_a4_subset_all.sh').write_text(s)
