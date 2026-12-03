from pathlib import Path
p=Path('probe_a4_gradients_strict_retry.py').read_text()
p=p.replace('import sys,json,hashlib,runpy,importlib,copy','import sys,json,hashlib,runpy,importlib,copy,os,types')
p=p.replace("OUT=ROOT/'results/a4-gradient-strict-retry-20261118'","MODE=os.environ['RANGE_GRAD_MODE']\nOUT=ROOT/f'results/a4-range-gradient-{MODE}-20261118'")
p=p.replace(' m=block.self_attn.o_proj',''' m=block.self_attn.o_proj
 if MODE == 'detached':
  original=m.act_quantizer.fake_quant
  def detached_quant(self,x,scale,round_zero_point):
   return original(x,scale.detach(),round_zero_point.detach() if round_zero_point is not None else None)
  m.act_quantizer.fake_quant=types.MethodType(detached_quant,m.act_quantizer)''')
p=p.replace('   zero=(wq==0).all(0)','''   zero=(wq==0).all(0)
   z=x[image]/(s+1e-5);pre=x[image]/(before['self_attn.o_proj.vision_smooth_scale']+1e-5)
   step=z.abs().amax(-1)/7
   support_extra={'scale1430_pretruncate':float(before['self_attn.o_proj.vision_smooth_scale'][1430]),'raw_activation1430_absmax':float(x[image][:,1430].abs().max()),'scaled_absmax_before_trunc_median':float(pre.abs().amax(-1).float().median()),'scaled_absmax_after_trunc_median':float(z.abs().amax(-1).float().median()),'step_after_trunc_min':float(step.min()),'step_after_trunc_max':float(step.max()),'step_below_1e5_fraction':float((step<1e-5).float().mean()),'step_above_1e4_fraction':float((step>1e4).float().mean())}''')
p=p.replace('support.update(support_channel);','support.update(support_channel);support.update(support_extra);')
a=p.index('def inspect(');b=p.index("mod=importlib.import_module",a)
p=p[:a]+'''def inspect(loss,block,j,text_part,vision_part,quant_out):
 s=block.self_attn.o_proj.vision_smooth_scale
 parts={}
 for name,value in [('text',text_part),('weighted_vision',vision_part)]:
  g,=torch.autograd.grad(value,s,retain_graph=True,allow_unused=True)
  parts[name]={'loss':float(value.detach()),'gradient':g.detach().float().cpu().tolist() if g is not None else None}
 loss.backward()
 r={'sample_index':j,'block_loss':float(loss.detach()),'parts':parts,'support':dict(support),'gradients':{n:stats(p.grad) for n,p in block.named_parameters() if 'smooth_scale' in n},'optimizer_steps':0,'quant_out_sha256':hashlib.sha256(quant_out.detach().float().cpu().numpy().tobytes()).hexdigest()}
 r['vision_oproj_gradient_channels']=s.grad.detach().float().cpu().tolist()
 before_truncated=before['self_attn.o_proj.vision_smooth_scale'].clone()
 from quantize.utils import truncate_number
 r['scale_unchanged_after_expected_truncation']=torch.equal(s.detach(),truncate_number(before_truncated))
 rows.append(r)
 (OUT/'samples.json').write_text(json.dumps(rows,indent=2))
 print('RANGE_GRAD_SAMPLE',MODE,j,r['block_loss'],r['gradients']['self_attn.o_proj.vision_smooth_scale'],flush=True)
 if j==3:raise ProbeComplete()
''' +p[b:]
p=p.replace('inspect(loss, qlayer, j)','inspect(loss, qlayer, j, text_diff.sum()/total_mask, vision_diff.sum()/total_mask, quant_out)')
compile(p,'probe_range_gradient.py','exec');Path('probe_range_gradient.py').write_text(p)
s=Path('run_a4_gradients_strict_retry.sh').read_text().replace('probe_a4_gradients_strict_retry.py','probe_range_gradient.py').replace('a4-gradient-strict-retry-runtime-20261118','a4-range-gradient-${RANGE_GRAD_MODE}-runtime-20261118')
Path('run_range_gradient.sh').write_text(s)
