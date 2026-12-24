from pathlib import Path
s=Path('gate.py').read_text()
h=s[:s.index('    from rank_features import setup')].replace('gate21=True','gate21=True;threshold=[1.];current=[0]').replace('best<0.9*err[0]','best<(1-threshold[0])*err[0]')
assert 'best<(1-threshold' in h
h+="""    from pilot import collect
    collect(model,'q',threshold,counts)
    raise Complete()
class Complete(Exception):pass
"""
h+=next(l for l in s.splitlines() if l.startswith('argv='))+'\n'
h+="""try:
    with patch.object(formal,'evaluate_model',traced),patch.object(sys,'argv',argv):budget.main()
except Complete:pass
assert (Path(__file__).resolve().parent/'q0.2.pt').is_file()
"""
compile(h,'pilot_quant.py','exec')
Path('pilot_quant.py').write_text(h)
