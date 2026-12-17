#!/usr/bin/env python3
"""Build a fresh V3.1 universe; never impersonate the historical sealed bytes."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'core'),str(ROOT/'experiments')]
import torch
from test_pure_core import setup_universe
from universe_4d_pure_core import UniverseBridge,rand,norm,rotations
from weil_metric import checked_gram
from step2_v31_audit import audit_spectrum,digest
from step2_v2_core import modal_tensor,contract
from cayley_v12 import rollout_a

def build(dim,device,out):
    start=time.monotonic();torch.set_num_threads(4);torch.set_default_dtype(torch.float64)
    locks=json.loads((ROOT/'provenance/SOURCE_SHA256_LOCKS.json').read_text())
    before={k:digest(ROOT/k) for k in locks}
    if before!=locks:raise ValueError('locked source or fixture mismatch')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    state=out/'PURE_CORE_STATE.safetensors';receipt=out/'BUILD_RECEIPT.json'
    if state.exists() or receipt.exists():raise FileExistsError('Choose a new output directory; no overwrite')
    shape=(4,4,4) if dim==256 else (16,16,8)
    M,m2=checked_gram(device);u,truth,fit,root,z0,nlow=setup_universe(M,shape,device)
    spec=audit_spectrum(u);n=16 if dim==256 else 64
    B=modal_tensor(u,n);G=rotations(u.grid.size,4,.7,2026,device);G[::3,:,0]*=-1
    ug=u.gauge(G,transport_basis=True);Bg=modal_tensor(ug,n);del ug
    gauge=float((Bg-B).norm()/B.norm());x=rand((16,n),2027,device)*.03
    energy=float(((x*contract(x,B)).sum(-1).abs()/(x.norm(dim=-1)**3*B.norm())).max())
    rolls={f'{name}_{dt}':rollout_a(x.clone(),B,u.lam[:n],nu,dt=dt) for dt in (.05,.005) for name,nu in [('inviscid',0.),('viscous',u.nu)]}
    checks={'M2':m2['positive'] and m2['no_loading_or_clipping'],'V43':fit['pass'],'spectrum':spec['pass_'],'M4':energy<1e-13 and float(B.norm())>0,'gauge':gauge<1e-12,'cayley':all(not v['blew_up'] and (v['max_relative_energy_drift']<1e-11 if k.startswith('inviscid') else v['max_step_energy_increase_over_initial']<1e-12) for k,v in rolls.items())}
    if not all(checks.values()):raise RuntimeError(str(checks))
    bridge=UniverseBridge(u);widths=[dim//2,dim*3//4,dim,dim*7//8,dim*5//8];fields=torch.stack([bridge.embed(h/norm(h)) for h in [rand((w,),80+i,device) for i,w in enumerate(widths)]])
    bridge.save(state,.033*fields[2],fields,widths,1.,.005)
    restored,_=UniverseBridge.load(state,device);check=audit_spectrum(restored.u);assert check['pass_']
    result={'status':'PASS','historical_sealed_replay':False,'recomputed_spectrum':True,'dim':dim,'N_flow':n,'device':device,'torch_version':str(torch.__version__),'state_sha256':digest(state),'state_bytes':state.stat().st_size,'checks':checks,'M2':m2,'connection_fit':fit,'spectrum':spec,'roundtrip_spectrum':check,'B_norm':float(B.norm()),'tensor_energy_error':energy,'tensor_gauge_error':gauge,'rollouts':rolls,'elapsed_seconds':time.monotonic()-start,'scope':'Fresh finite construction using seeded synthetic connection observations; not historical byte seal or real OLMoE training.'}
    result['source_hashes_before']=before;result['source_hashes_after']={k:digest(ROOT/k) for k in locks}
    if result['source_hashes_after']!=before:raise ValueError('source modified during build')
    receipt.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('PASS',dim,'state',state,'sha256',result['state_sha256'],'seconds',result['elapsed_seconds']);return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dim',type=int,choices=[256,8192],default=256);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--out',type=Path,default=Path('generated/universe'));a=p.parse_args();build(a.dim,a.device,a.out)
