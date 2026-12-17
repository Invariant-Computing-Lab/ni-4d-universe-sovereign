"""Offline exact DOF, Lanczos, finite-difference/energy tests of candidate production code."""
import json,math,time,torch
from sovereign_local import ROOT,locks,rand,geometry,a2,Sovereign,MatchedMLP,MatchedQuadratic
from sovereign_gpu import a2_production,source_hashes,safe
from cayley_v12 import cayley_step
from publication_models import SPECS,build,dof,SpectralMLP,pca_frame,save_checkpoint
from torch.nn.utils import parametrize
from step2_v31_audit import load_sealed

def main():
 torch.set_num_threads(1);start=time.monotonic();pre=locks();sealed,_=load_sealed(ROOT/'LOCAL_CORE_FIXTURE.safetensors','cpu',local_fixture=True)
 d=128;W=[rand((d,d),100+i,'cpu')/math.sqrt(d)*.025 for i in range(4)]
 def trajectory(seed,n):
  x=rand((n,d),seed,'cpu')*.1;out=[x]
  for w in W:x=x+torch.tanh(x@w);out.append(x)
  return out
 train=trajectory(711,8192);val=trajectory(712,2048);f,g,aud,A=geometry(sealed,train[:4],val[:4],16);dense=a2(sealed,A);sparse=a2_production(sealed,A)
 errors={k:abs(dense[k]['L_min']-sparse[k]['L_min']) for k in ('canonical','flat','eps_0.05','eps_0.25','scale_1.25')}
 n=64;B=rand((n,n,n),223,'cpu');B=(B-B.transpose(-1,-2))*.5;B*=56.5/B.norm();lam=torch.linspace(1.,2.,n,dtype=torch.float64);z=rand((5,8,n),224,'cpu');m=Sovereign(B,lam,z);p=sum(v.numel() for v in m.parameters());dofs=[sum(v.numel() for v in z.parameters()) for z in (m,MatchedMLP(n,p),MatchedQuadratic(n,p))];m16=Sovereign(f['canonical']['B'],f['canonical']['lam'],torch.stack([x@f['canonical']['chart'] for x in train]));p16=sum(v.numel() for v in m16.parameters());dofs16=[sum(v.numel() for v in z.parameters()) for z in (m16,MatchedMLP(16,p16),MatchedQuadratic(16,p16))]
 x=rand((4,n),99,'cpu');x.requires_grad_();q=rand(x.shape,100,'cpu');loss=(m(x)*q).sum();loss.backward();grads=[float(v.grad.abs().max()) for v in m.parameters()];fd={};eps=1e-6
 for name,v in m.named_parameters():
  idx=tuple(0 for _ in v.shape);ad=float(v.grad[idx]);base=float(v[idx].detach())
  with torch.no_grad():
   v[idx]=base+eps;plus=float((m(x)*q).sum());v[idx]=base-eps;minus=float((m(x)*q).sum());v[idx]=base
  fd[name]=dict(autograd=ad,finite_difference=(plus-minus)/(2*eps),abs_error=abs(ad-(plus-minus)/(2*eps)))
 with torch.no_grad():
  B,R,d,dt=m.operator();y,_=cayley_step(x,B,R,d,dt);mid=(x+y)*.5;energy_res=float((.5*(y.square().sum(-1)-x.square().sum(-1))+dt*(mid.square()*d).sum(-1)).abs().max());a=m(x);m.freeze_eval();cached=float((a-m(x)).abs().max());m._cached=None
  z,_=cayley_step(x,B,R,torch.zeros_like(d),.05);invis=float(((z.square().sum(-1)/x.square().sum(-1))-1).abs().max())
 models64=[build(dict(B=B,lam=lam),torch.randn(9,8,64,dtype=torch.float64),kind) for _,_,kind in SPECS];models16=[build(f['canonical'],torch.stack([x@f['canonical']['chart'] for x in train]),kind) for _,_,kind in SPECS];p64=[sum(a.numel() for a in m.parameters()) for m in models64];p16all=[sum(a.numel() for a in m.parameters()) for m in models16];
 sn=models64[4];sn.eval();xx=torch.randn(4,64,dtype=torch.float64);yy=sn(xx);yy.sum().backward();sn_grad=all(a.grad is not None and bool(torch.isfinite(a.grad).all()) for a in sn.parameters());sv=[float(torch.linalg.matrix_norm(l.weight,ord=2).detach()) for l in (sn.up,sn.down)];
 pf,pa=pca_frame(sealed,train,16);pca_energy=float(sum((x@pf['chart']).square().sum() for x in train)/sum(x.square().sum() for x in train));canon_energy=float(sum((x@f['canonical']['chart']).square().sum() for x in train)/sum(x.square().sum() for x in train));
 import tempfile
 from safetensors.torch import load_file
 from pathlib import Path
 with tempfile.TemporaryDirectory() as tmp:
  ck=Path(tmp)/'sample.safetensors';meta=save_checkpoint(ck,models16[0],f['canonical'],dict(kind='full',dof=2058,train_RMS=1.,best_step=1,best_validation_four_step_mse=0.1));loaded=load_file(str(ck));checkpoint_roundtrip=all(torch.equal(v,loaded['model.'+k]) for k,v in models16[0].state_dict().items()) and torch.equal(loaded['frame.chart'],f['canonical']['chart']) and meta['bytes']==ck.stat().st_size
 checks=dict(sources=pre==locks() and len(source_hashes())==3,rayleigh_witness=sparse['pass_'] and dense['pass_'],lanczos_dense_agreement=max(errors.values())<1e-8,exact_64_dof=p64==[131106,131106,131105,131106,131106,131106,2082,131105],exact_16_dof=p16all==[2058,2058,2057,2058,2058,2058,138,2057],cayley_gradient=all(math.isfinite(v) for v in grads) and max(v['abs_error'] for v in fd.values())<1e-7,cayley_energy_identity=max(energy_res,invis)<1e-11,cached_forward=cached<1e-12,spectral_and_pca=sn_grad and all(math.isfinite(a) and 0.95<a<1.1 for a in sv) and pa['orthogonality_error']<1e-12 and pca_energy>=canon_energy-1e-12,checkpoint_roundtrip=checkpoint_roundtrip)
 report=dict(scope='CPU fixture; 64-mode synthetic skew tensor with norm 56.5; not CUDA or OLMoE',checks=checks,pass_=all(checks.values()),dense_vs_lanczos_abs_errors=errors,N64_dofs=p64,N16_dofs=p16all,spectral_weight_norms=sv,spectral_gradients_finite=sn_grad,pca_train_energy=pca_energy,canonical_train_energy=canon_energy,gradient_finite_difference=fd,energy_identity_abs_error=energy_res,inviscid_relative_error=invis,cached_forward_max_abs=cached,elapsed_seconds=time.monotonic()-start)
 (ROOT/'LOCAL_PRODUCTION_PATH_TESTS.json').write_text(json.dumps(safe(report),indent=2,allow_nan=False));print(checks,flush=True)
if __name__=='__main__':main()
