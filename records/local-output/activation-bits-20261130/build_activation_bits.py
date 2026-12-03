from pathlib import Path
p=Path('eval_eos_a4_subset.py').read_text()
p=p.replace('    bias=float(os.environ[\'EOS_BIAS\'])','    bias=0.0')
p=p.replace('"eos-a4-subset-"+os.environ[\'EOS_BIAS\']','"activation-bits-"+os.environ[\'ACT_PROBE\']')
needle='            assert all(m.act_quantizer.n_bits == 4 and m.weight_quantizer.n_bits == 4 for n,m in modules)'
assert p.count(needle)==1
p=p.replace(needle,needle+'''
            bits=int(os.environ['ACT_PROBE'])
            assert bits in (6,8)
            for _,module in modules:
                module.act_quantizer.change_n_bits(bits)
            assert all(m.act_quantizer.n_bits==bits and m.weight_quantizer.n_bits==4 for _,m in modules)''')
a=p.index('            (output/"probe_metadata.json").write_text')
b=p.index('            return evaluate_model',a)
p=p[:a]+'''            (output/"probe_metadata.json").write_text(json.dumps({"activation_bits":bits,"weight_bits":4,"quantized_linears":len(modules),"cmc_count":216,"scope":"Inference activation bit-width change; original A4 calibration and CMC; no EOS bias"},indent=2))
'''+p[b:]
compile(p,'eval_activation_bits.py','exec')
Path('eval_activation_bits.py').write_text(p)
s=Path('run_eos_a4_subset.sh').read_text().replace('eval_eos_a4_subset.py','eval_activation_bits.py').replace('--variant w4a4-original-a4-eos','--variant "${PROBE_VARIANT:-w4a4-original-a4-eos}"').replace('eos-a4-subset-${EOS_BIAS}-inference','activation-bits-${ACT_PROBE}-inference')
Path('run_activation_bits.sh').write_text(s)
