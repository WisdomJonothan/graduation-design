import torch,json,hashlib
from pathlib import Path
from statistics import median
from safetensors import safe_open
from rotation_joint import rotated
from rotation_probe import signs_for,quant
torch.set_num_threads(2)
root=Path.cwd();mp=root/'models/Qwen2.5-VL-3B-Instruct'
idx=json.loads((mp/'model.safetensors.index.json').read_text())['weight_map']
cfg=json.loads((mp/'config.json').read_text());eps=cfg.get('rms_norm_eps',cfg.get('text_config',{}).get('rms_norm_eps',1e-6))
def tensor(key):
 with safe_open(mp/idx[key],framework='pt',device='cpu') as f:return f.get_tensor(key).to(torch.bfloat16)
nw=tensor('model.layers.3.input_layernorm.weight')
def err(a,b):return float((a.float()-b.float()).square().mean().sqrt()/b.float().square().mean().sqrt().clamp_min(1e-12))
rows=[]
with torch.inference_mode():
 for bits in (4,8):
  sp=next((root/f'results/w4a{bits}-work/training').rglob('mas_parameters.pth'))
  scales=torch.load(sp,map_location='cpu',weights_only=True)[3]
  old=torch.load(root/f'results/w4a{bits}-work/cmc-rank02.pt',map_location='cpu',weights_only=True,mmap=True)['vision']
  for proj in ('q_proj','k_proj','v_proj'):
   name=f'model.language_model.layers.3.self_attn.{proj}'
   w=tensor(f'model.layers.3.self_attn.{proj}.weight');b=tensor(f'model.layers.3.self_attn.{proj}.bias')
   st=scales[f'self_attn.{proj}.text_smooth_scale'].to(w);sv=scales[f'self_attn.{proj}.vision_smooth_scale'].to(w)
   cmcp=Path(f'/homeB/wujiaheng/masquant-rotation-calA{bits}-20261201')/(name+'.pt')
   c=torch.load(cmcp,map_location='cpu',weights_only=True)
   assert c['manifest']['scales_sha']==hashlib.sha256(sp.read_bytes()).hexdigest()
   l,r=c['L'].to(w),c['R'].to(w);ol,orr=old[name]['L'].to(w),old[name]['R'].to(w)
   signs=signs_for(w.shape[-1],2,'cpu',w.dtype)
   wrt=rotated(w*st,signs,128);qwr=quant(wrt);qwo=quant(w*st)
   for sample in range(4):
    data=torch.load(root/f'results/block3-clean-replay/native-sdpa/block-input-{sample}.pt',map_location='cpu',weights_only=False)
    h=data['args'][0];norm=h.float()*torch.rsqrt(h.float().square().mean(-1,keepdim=True)+eps)
    x=nw*norm.to(h.dtype)
    masks=data['kwargs']['multi_modal_mask']
    for mode,mask,s in (('image',masks[1],sv),('text',masks[2],st)):
     mask=mask[0]
     if mask.ndim==2:mask=mask[:,0]
     xx=x[0,mask.bool()];assert len(xx)>0
     target=torch.nn.functional.linear(xx,w,b);z=xx/s;zr=rotated(z,signs,128);wrm=rotated(w*s,signs,128)
     noquant=torch.nn.functional.linear(zr,wrm)+b
     # W4-only means unquantized activations plus matching visual CMC.
     wo=torch.nn.functional.linear(zr,qwr)
     full=torch.nn.functional.linear(quant(zr),qwr)
     native=torch.nn.functional.linear(quant(z),qwo)+b
     native_wo=torch.nn.functional.linear(z,qwo)+b
     if mode=='image':
      correction=(zr@l)@r;wo+=correction;full+=correction
      oc=(z@ol)@orr;native+=oc;native_wo+=oc
     wo=wo+b;full=full+b
     rows.append({'scale_source':f'A{bits}','projection':proj,'modality':mode,'sample':sample,'tokens':len(xx),'noquant_rot_bf16':err(noquant,target),'rot_W4_only_CMC':err(wo,target),'rot_W4A4_CMC':err(full,target),'native_W4_only_CMC':err(native_wo,target),'native_W4A4_CMC':err(native,target),'finite':bool(torch.isfinite(full).all())})
   print('done',bits,proj,flush=True)
  del old
out=root/'results/rotation-cpu-realdata-exactorder-20261201';out.mkdir(exist_ok=False)
(out/'samples.json').write_text(json.dumps(rows,indent=2))
summary={}
for bits in (4,8):
 for proj in ('q_proj','k_proj','v_proj'):
  for mode in ('image','text'):
   rr=[r for r in rows if r['scale_source']==f'A{bits}' and r['projection']==proj and r['modality']==mode]
   summary[f'A{bits}:{proj}:{mode}']={k:median(r[k] for r in rr) for k in ('noquant_rot_bf16','rot_W4_only_CMC','rot_W4A4_CMC','native_W4_only_CMC','native_W4A4_CMC')}
(out/'summary.json').write_text(json.dumps(summary,indent=2))
(out/'manifest.json').write_text(json.dumps({'device':'cpu','threads':2,'samples':[0,1,2,3],'layer_index':3,'input':'native-sdpa saved complete block input; original Qwen RMSNorm order','bits':'both sources evaluated W4A4','weight_only':'W4 plus original-rank matching CMC, activation unquantized','parameters_tuned':False,'scope':'local projection relative RMS, not model score or global equivalence gate'},indent=2))
print(json.dumps(summary,indent=2))
