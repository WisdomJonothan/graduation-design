from pathlib import Path as P
s=P('probe.py').read_text(encoding='utf-8-sig')
s=s.replace("P('cache/dev.json')","P('real/dev.json')").replace("HOME/'cache'/","HOME/'real'/").replace("r['split']=='dev'","r['split']=='real'")
s=s.replace("for k in 'abc':","for k in 'ab':").replace("  j=r['changed']","  j=0")
s=s.replace("answer==r['b' if k=='b' else 'a']","' '.join(answer.lower().split()) in r['accepted'][int(k=='b')]")
a=s.index('    if not q:');b=s.index('    scores.append',a)
s=s[:a]+s[b:]
a=s.index("  result.update(");b=s.index("  results.append",a)
s=s[:a]+"""  result.update(pair=result['ok_a'] and result['ok_b'],sign=result['d_a']>0>result['d_b'],D=result['d_a']-result['d_b'])
"""+s[b:]
s=s.replace("c=rate('ok_c'),background_flip=rate('flip'),","").replace(",noise=mean(r['noise'] for r in items)","")
a=s.index('   if opt.arm in');b=s.index('  if (i+1)',a)
s=s[:a]+s[b:]
s=s.replace('max_new_tokens=16','max_new_tokens=32')
compile(s,'real_probe.py','exec')
P('real_probe.py').write_text(s)
s=P('dispatch.py').read_text(encoding='utf-8-sig').replace("P('runs')","P('real_runs')").replace("'probe.py'","'real_probe.py'").replace("'worker'+gpu","'realworker'+gpu")
a=s.index(" for arm in");b=s.index("def free()")
s=s[:a]+""" for arm in ['bf','mas','splitbf','split']:
  if P('runs',arm,'done.json').exists():yield arm,arm,-1
"""+s[b:]
s=s.replace("if P('layers.json').exists() and all(done(k) or (out/(k+'.failed')).exists() for k,a,j in jobs()):break","if all(done(k) or (out/(k+'.failed')).exists() or P('runs',k+'.failed').exists() for k in ['bf','mas','splitbf','split']):break")
compile(s,'real_queue.py','exec')
P('real_queue.py').write_text(s)
