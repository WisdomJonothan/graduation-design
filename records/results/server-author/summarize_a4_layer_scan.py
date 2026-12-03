from pathlib import Path
import json,statistics
r=Path('results/answer-position/original-a4-layer-scan')
rows=[json.loads((r/f'scan-{i}.json').read_text()) for i in range(16)]
summary=[]
for layer in range(36):
 a=[x['layers'][layer] for x in rows]
 summary.append({'layer':layer,'median_kl_increase_vs_noact':statistics.median(x['kl_change_vs_noact'] for x in a),'kl_increased_samples':sum(x['kl_change_vs_noact']>0 for x in a),'bf16_firsttoken_matches':sum(x['first_token_match'] for x in a)})
(r/'sensitivity_summary.json').write_text(json.dumps({'samples':16,'scope':'development16; one block A4 against all-activation-disabled W4+fixedscalesCMC; nonadditive sensitivity, not task accuracy','layers':summary},indent=2))
print('SENSITIVITY_SUMMARY_COMPLETE')
