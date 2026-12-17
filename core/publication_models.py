"""Train-only modal bases; publication controls and exact active parameter counts."""
import math,copy,gc,time
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import spectral_norm
from sovereign_local import Sovereign,MatchedMLP,modal_states
from step2_v31_audit import metrics
SPECS=[('sovereign_4d_canonical','canonical','full'),('sovereign_4d_flat','ablation_flat','full'),('sovereign_pca64_cayley','pca','W_only'),('euclidean_mlp_matched','canonical','mlp'),('euclidean_mlp_spectral_norm','canonical','spectral'),('euclidean_pca64_mlp','pca','mlp'),('sovereign_4d_B0_only','canonical','B0_only'),('sovereign_4d_W_only','canonical','W_only')]
HORIZONS=(50,200,500,1000)
def dof(n,kind):
 p=n*n*(n-1)//2+n*(n-1)//2+n+2
 return n*(n-1)//2+n+2 if kind=='B0_only' else p-1 if kind=='W_only' else p
class AblatedSovereign(Sovereign):
 def __init__(self,B,lam,z,kind):
  super().__init__(B,lam,z);self.kind=kind
  if kind=='B0_only':
   del self.W;self.register_buffer('W',B.new_zeros(self.n,len(self.i)))
  elif kind=='W_only':
   del self.alpha_raw;self.register_buffer('alpha_raw',B.new_tensor(float('-inf')));self.B0.zero_()
class MaskedWeight(nn.Module):
 def __init__(self,ids,h,n):
  super().__init__();self.register_buffer('ids',ids);self.h=h;self.n=n
 def forward(self,v):return v.new_zeros(self.h*self.n).scatter(0,self.ids,v).view(self.h,self.n).T
 def right_inverse(self,w):return w.T.reshape(-1)[self.ids]
class SpectralMLP(nn.Module):
 def __init__(self,n,p):
  super().__init__();base=MatchedMLP(n,p);self.up=base.up;self.down=nn.Linear(base.h,n,bias=False,dtype=torch.float64);self.bias=base.bias
  parametrize.register_parametrization(self.down,'weight',MaskedWeight(base.ids,base.h,n),unsafe=True)
  spectral_norm(self.up);spectral_norm(self.down)
 def forward(self,x):return x+self.down(F.silu(self.up(x)))+self.bias
@torch.no_grad()
def pca_frame(sealed,train,n):
 E=sealed.V[:,:train[0].shape[-1]];d=E.shape[1];C=torch.zeros(d,d,device=E.device,dtype=torch.float64)
 for x in train:C.addmm_(x.T,x)
 vals,Q=torch.linalg.eigh(C);chart=Q[:,-n:].flip(1).contiguous();phi=E@chart
 return dict(chart=chart,phi=phi,B=chart.new_zeros(n,n,n),lam=chart.new_ones(n),nu=0.),dict(method='train-only uncentered PCA/SVD; optimal projected energy through origin',train_top_eigenvalues=vals[-n:].flip(0).tolist(),orthogonality_error=float((chart.T@chart-torch.eye(n,device=chart.device,dtype=chart.dtype)).abs().max()))
def build(frame,z,kind):
 n=z.shape[-1];p=dof(n,kind)
 if kind=='mlp':return MatchedMLP(n,p)
 if kind=='spectral':return SpectralMLP(n,p)
 return AblatedSovereign(frame['B'].clone(),frame['lam'],z,kind)
@torch.no_grad()
def rollout(m,x):
 initial=x.square().sum(-1);alive=torch.ones(len(x),dtype=torch.bool,device=x.device);out={};peak=x.new_tensor(1.)
 sovereign=isinstance(m,Sovereign)
 for k in range(1,1001):
  x=m(x);e=x.square().sum(-1);alive &= torch.isfinite(e);ratios=e/initial
  if sovereign:peak=torch.maximum(peak,torch.where(alive,ratios,torch.inf).max())
  if k in HORIZONS:
   r=ratios[alive];out[str(k)]=dict(finite_fraction=float(alive.double().mean()),median_energy_ratio=float(r.median()) if len(r) else None,max_energy_ratio=float(r.max()) if bool(alive.all()) else 'INF',median_scope='finite survivors only')
 return out,dict(all_steps_finite=bool(alive.all()),all_steps_max_ratio=float(peak)) if sovereign else None
@torch.no_grad()
def acc(m,z,horizons):
 out={}
 # Reuse predictions across horizons, all valid starts; chunks bound solve workspace.
 ys={k:[] for k in horizons};ts={k:[] for k in horizons}
 for s in range(len(z)-min(horizons)):
  for part in range(0,z.shape[1],1024):
   x=z[s,part:part+1024]
   for k in range(1,min(max(horizons),len(z)-1-s)+1):
    x=m(x)
    if k in ys:ys[k].append(x);ts[k].append(z[s+k,part:part+1024])
 for k in horizons:out[{1:'one_step',4:'four_step',8:'eight_step'}[k]]=metrics(torch.cat(ys[k]),torch.cat(ts[k]))
 return out

def section_b_publication(sealed,frames,train,val,test,training_dtype=torch.float32,steps=500,on_model=None,on_checkpoint=None):
 from sovereign_gpu import gauge_error
 n=frames['canonical']['B'].shape[0];dev=sealed.device;res={};frames=dict(frames);frames['pca'],pca=pca_frame(sealed,train[:9],n)
 rng=torch.Generator().manual_seed(802);ids_all=torch.randint(len(train[0]),(steps,128),generator=rng);starts_all=torch.randint(5,(steps,128),generator=rng);prepared={}
 for fn,f in frames.items():
  chart=f['chart'];tr=torch.stack([x@chart for x in train[:9]]);scale=float(tr.square().mean().sqrt());assert math.isfinite(scale) and scale>0
  groups={'train':train[:9],'validation':val[:9],'test':test[:9],'ood_test':test[8:13]}
  frac={k:float(sum((x@chart).square().sum() for x in ss)/sum(x.square().sum() for x in ss)) for k,ss in groups.items()}
  prepared[fn]=(scale,frac,*(modal_states(ss,chart,scale) for ss in (train[:9],val[:9],test[:9],test[8:13])))
 @torch.no_grad()
 def vl(m,v):
  total=0.;was=m.training;m.eval()
  if isinstance(m,Sovereign):m.freeze_eval()
  # all five starting depths, all validation tokens, same criterion across models
  for s in range(5):
   for q in v.split(1024,dim=1):
    x=q[s]
    for _ in range(4):x=m(x)
    total+=float((x-q[s+4]).square().sum())
  if isinstance(m,Sovereign):m._cached=None
  m.train(was);return total/(5*v.shape[1]*n)
 for name,fn,kind in SPECS:
  begin=time.monotonic();f=frames[fn];scale,frac,zd,vd,td,ood=prepared[fn];z=zd.to(training_dtype);v=vd.to(training_dtype)
  torch.manual_seed(801);m=build(dict(f,B=f['B']*scale),z,kind).to(device=dev,dtype=training_dtype);p=sum(a.numel() for a in m.parameters());assert p==dof(n,kind),(name,p,dof(n,kind))
  initial_alpha=float(F.softplus(m.alpha_raw).detach()) if isinstance(m,Sovereign) else None
  wd=.01 if kind=='spectral' else 0.;opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=wd);best=math.inf;best_state=None;best_step=None;hist=[];nonfinite=0;completed=0
  for j in range(steps):
   lr=.001*(j+1)/20 if j<20 else .00005+.5*(.001-.00005)*(1+math.cos(math.pi*(j+1-20)/(steps-20)))
   for group in opt.param_groups:group['lr']=lr
   ids=ids_all[j].to(dev);s=starts_all[j].to(dev);seq=z[s[None,:]+torch.arange(5,device=dev)[:,None],ids[None,:]]
   opt.zero_grad();one=m(seq[:-1].flatten(0,1)).reshape_as(seq[1:]);x=one[0]
   for _ in range(3):x=m(x)
   loss=.5*(one-seq[1:]).square().mean()+.5*(x-seq[4]).square().mean()
   if not bool(torch.isfinite(loss)):nonfinite+=1;break
   loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
   if not bool(torch.isfinite(gn)):nonfinite+=1;break
   opt.step();completed+=1
   if (j+1)%25==0 or j==0 or j==steps-1:
    vv=vl(m,v);hist.append(dict(step=j+1,lr=lr,train_mse=float(loss.detach()),validation_four_step_mse=vv,gradient_norm=float(gn)))
    if math.isfinite(vv) and vv<best:best=vv;best_step=j+1;best_state={k:a.detach().clone() for k,a in m.state_dict().items()}
    if not math.isfinite(vv):nonfinite+=1
  if best_state is None:raise RuntimeError(name+' no finite validation checkpoint')
  m.load_state_dict(best_state);m.eval();del opt,best_state
  saved=on_checkpoint(name,m,f,dict(kind=kind,dof=p,train_RMS=scale,best_step=best_step,best_validation_four_step_mse=best)) if on_checkpoint else None
  m64=copy.deepcopy(m).double()
  if isinstance(m,Sovereign):m.freeze_eval();m64.freeze_eval()
  # Cache realized SN weights for evaluation without altering the trained mapping.
  if kind=='spectral':
   for model in (m,m64):
    with torch.no_grad():
     for key in ('up','down'):
      layer=getattr(model,key);w=layer.weight.detach().clone();b=layer.bias.detach().clone() if layer.bias is not None else None
      dense=nn.Linear(w.shape[1],w.shape[0],bias=b is not None,device=w.device,dtype=w.dtype);dense.weight.copy_(w)
      if b is not None:dense.bias.copy_(b)
      setattr(model,key,dense)
  a=acc(m,td.to(training_dtype),(1,4,8));ao=acc(m,ood.to(training_dtype),(1,4));r,rr=rollout(m,td[0].to(training_dtype));r64,rr64=rollout(m64,td[0]);ge=gauge_error(sealed,f,m64,scale,test[0],name.startswith('sovereign_4d'))
  res[name]=dict(dof=p,chart=fn,weight_decay=wd,train_RMS=scale,captured_ambient_energy_fraction=frac,alpha_B_initial=initial_alpha,alpha_B_selected=float(F.softplus(m.alpha_raw).detach()) if isinstance(m,Sovereign) else None,dt_selected=float(.25*torch.sigmoid(m.dt_raw).detach()) if isinstance(m,Sovereign) else None,history=hist,best_step=best_step,best_validation_four_step_mse=best,nonfinite_training_or_validation_events=nonfinite,optimizer_steps_completed=completed,accuracy=a,unseen_depth_L10_L14_ood=ao,rollout=r,rollout_fp64=r64,all_steps_fp32=rr,all_steps_fp64=rr64,gauge_ood_relative_error=ge,elapsed_seconds=time.monotonic()-begin,best_checkpoint_artifact=saved)
  print('publication_model_done',name,'best',best_step,'events',nonfinite,'1000',r['1000'],'seconds',res[name]['elapsed_seconds'],flush=True)
  if on_model:on_model(name,res[name])
  del m,m64,z,v;gc.collect();torch.cuda.empty_cache() if dev.type=='cuda' else None
 stable=all(v['nonfinite_training_or_validation_events']==0 and v['optimizer_steps_completed']==steps and all(v[k]['all_steps_finite'] and v[k]['all_steps_max_ratio']<=1+1e-6 for k in ('all_steps_fp32','all_steps_fp64')) for name,v in res.items() if name.startswith('sovereign'))
 matched=all(res[name]['dof']==dof(n,kind) for name,_,kind in SPECS[:6]);gauge=all(v['gauge_ood_relative_error']<1e-4 if name.startswith('sovereign_4d') else v['gauge_ood_relative_error']>.5 for name,v in res.items())
 return dict(models=res,matched_dof=matched,training_protocol_pass=all(v['optimizer_steps_completed']==steps and v['nonfinite_training_or_validation_events']==0 for v in res.values()),sovereign_stable=stable,gauge_pass=gauge,pca=pca,optimizer_steps_per_model=steps,training_dtype=str(training_dtype),tf32=False,scope='8 transitions train, 4 depth-held-out; random layer starts; 1000 steps both dtypes; PCA through origin; PCA-Cayley one fewer DOF; spectral weight decay exception; transported 4D vs frozen Euclidean projection',ablation_B0_vs_W={k:res[k]['accuracy'] for k in ('sovereign_4d_canonical','sovereign_4d_B0_only','sovereign_4d_W_only')},pca64_vs_v43_basis={k:res[k]['captured_ambient_energy_fraction'] for k in ('sovereign_4d_canonical','sovereign_4d_flat','sovereign_pca64_cayley')},spectral_norm_mlp_vs_sovereign={k:res[k]['rollout_fp64'] for k in ('sovereign_4d_canonical','euclidean_mlp_spectral_norm')},unseen_depth_L10_L14_ood={k:v['unseen_depth_L10_L14_ood'] for k,v in res.items()})


def save_checkpoint(path,model,frame,metadata):
 from pathlib import Path
 from safetensors.torch import save_file
 from step2_v31_audit import digest
 import os,json
 path=Path(path);tmp=path.with_suffix('.tmp')
 tensors={'model.'+k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()}
 for k in ('chart','phi','B','lam'):
  tensors['frame.'+k]=frame[k].detach().cpu().contiguous().clone()
 save_file(tensors,str(tmp),metadata={'experiment':'sovereign-publication-v1.3','model_spec':json.dumps(metadata,allow_nan=False)})
 os.replace(tmp,path)
 return dict(path=path.name,sha256=digest(path),bytes=path.stat().st_size,**metadata)
