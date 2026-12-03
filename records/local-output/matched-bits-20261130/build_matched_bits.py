from pathlib import Path
p=Path('eval_activation_bits.py').read_text().replace('"activation-bits-"+','"matched-bits-"+').replace('w4a4-original-a4-eos','matched-activation')
a=p.index('            changed=[n for n,m in modules')
b=p.index('            original_generate=',a)
p=p[:a]+'''            bits=int(os.environ['ACT_PROBE'])
            assert bits in (6,8)
            assert len(modules)==252
            assert sum(m.Lv is not None for _,m in modules)==216
            assert all(m.act_quantizer.n_bits==bits and m.weight_quantizer.n_bits==4 for _,m in modules)
'''+p[b:]
p=p.replace('Inference activation bit-width change; original A4 calibration and CMC; no EOS bias','Existing checkpoint calibrated for its inference activation bit-width and its matching CMC; no EOS bias')
compile(p,'eval_matched_bits.py','exec')
Path('eval_matched_bits.py').write_text(p)
s=Path('run_activation_bits.sh').read_text().replace('w4a4-work','w4a${ACT_PROBE}-work').replace('--abits 4','--abits "$ACT_PROBE"').replace('eval_activation_bits.py','eval_matched_bits.py').replace('w4a4-original-a4-eos','matched-activation').replace('activation-bits-','matched-bits-')
Path('run_matched_bits.sh').write_text(s)
p=Path('audit_activation_bits.py').read_text()
p=p.replace("'noact':'eos-random128-0-20261130'","'noact':'eos-random128-0-20261130','A6 matched':'matched-bits-6-20261130','A8 matched':'matched-bits-8-20261130'")
p=p.replace("'activation-bits-audit-20261130.json'","'matched-bits-audit-20261130.json'").replace('No EOS bias.','Matched groups use checkpoints calibrated at their own inference bit width with their paired CMC. No EOS bias.')
compile(p,'audit_matched_bits.py','exec')
Path('audit_matched_bits.py').write_text(p)
