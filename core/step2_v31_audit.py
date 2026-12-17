"""Weight-space spectral compilation on a model-derived O(4) connection.
Sealed V3.1 is read-only. Runtime uses projected nonlinear flow features and
shared analytical dictionaries, not a compensated full-rank baseline.
"""
import math,hashlib,json
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file,save_file
from universe_4d_pure_core import UniverseBridge
SEALED_SHA='b5c347e4f814077918f5c65467327fbd5e755c55b1adafc4a058474f5c692e65'
SEALED_BYTES=538379104
SEALED_REL='pure_core_v3_1/runs/f16da911d03f4c50a93aefb3e1d6f17c/PURE_CORE_STATE.safetensors'
CORE_SHA='384b78ff3a1e8afbcf19f8fb0d0441db4203f078306ec56370f2da689f18623d'
LOCAL_SHA='af28a36b5b2de8f2aa9485229d94ab09407d6aa953343552dc1832ded4f704ef'

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def load_sealed(path,device,*,local_fixture=False):
    path=Path(path);expected=LOCAL_SHA if local_fixture else SEALED_SHA
    if digest(path)!=expected:raise ValueError('sealed state SHA256 mismatch')
    if not local_fixture and path.stat().st_size!=SEALED_BYTES:raise ValueError('sealed state size mismatch')
    if digest(Path(__file__).with_name('universe_4d_pure_core.py'))!=CORE_SHA:raise ValueError('V3.1 core source mismatch')
    if digest(Path(__file__).parent/'original/Natura_M2_Weil_45dps_Reconstruction.py')!='9519c3e8c9527653295e8dc0d1a6915d90285d38435f49fd973908896b8ce58c':raise ValueError('M2 source mismatch')
    bridge,data=UniverseBridge.load(path,device);u=bridge.u;del data
    expected_shape=(4,4,4) if local_fixture else (16,16,8)
    if tuple(u.grid.shape)!=expected_shape or u.dim!=math.prod(expected_shape)*4 or u.V.dtype!=torch.float64:raise ValueError('wrong sealed shape/precision')
    if not torch.isfinite(u.lam).all() or float(u.lam.min())<=0:raise ValueError('invalid sealed spectrum')
    # Independent action checks in the exact saved frame, no recomputation of eigenvectors.
    ids=torch.linspace(0,u.dim-1,8,device=device).long();v=u.V[:,ids].T.contiguous();err=float(torch.linalg.vector_norm(u.L(v)-v*u.lam[ids,None])/torch.linalg.vector_norm(v*u.lam[ids,None]))
    orth=float(torch.linalg.vector_norm(v@v.T-torch.eye(len(ids),device=device,dtype=v.dtype)))
    if max(err,orth)>1e-12:raise ValueError('sealed eigenframe validation failed')
    return u,dict(sha256=expected,bytes=path.stat().st_size,dim=u.dim,eigen_action_error=err,orthogonality_error=orth,local_fixture=local_fixture,recomputed_spectrum=False)

def metrics(y,t):
    y=y.double().reshape(-1,y.shape[-1]);t=t.double().reshape_as(y);eps=1e-30
    a=torch.linalg.vector_norm(y,dim=-1);b=torch.linalg.vector_norm(t,dim=-1)
    r=torch.linalg.vector_norm(y-t,dim=-1)/b.clamp_min(eps);c=(y*t).sum(-1)/(a*b).clamp_min(eps)
    L=float(torch.linalg.vector_norm(y-t)/torch.linalg.vector_norm(t).clamp_min(eps));cos=float((y*t).sum()/(torch.linalg.vector_norm(y)*torch.linalg.vector_norm(t)).clamp_min(eps));mr=float(r.max());mc=float(c.min())
    good=bool(torch.isfinite(y).all() and torch.isfinite(t).all() and (b>eps).all() and (a>eps).all() and L<=.01 and mr<=.01 and cos>=.9999 and mc>=.9999)
    return dict(relative_l2=L,cosine=cos,max_row_relative_l2=mr,min_row_cosine=mc,pass_=good)


from universe_4d_pure_core import Universe,polar,eye,rotations



@torch.no_grad()
def make_universe(sealed,A):
    s=sealed.grid.smooth_section(A,sealed.section[0]);u=Universe(sealed.grid,A,sealed.M,s,sealed.gamma,sealed.nu,sealed.kappa,True)
    u.smooth_steps=sealed.smooth_steps;u.smooth_delta=sealed.smooth_delta;u.update_bounds();return u

@torch.no_grad()
def audit_spectrum(u):
    err=0.;den=0.;maxpair=0.
    for j in range(0,u.dim,128):
        a=u.V[:,j:j+128].T.contiguous();b=a*u.lam[j:j+128,None];res=u.L(a)-b;err+=float(res.square().sum());den+=float(b.square().sum());maxpair=max(maxpair,float((res.norm(dim=1)/b.norm(dim=1).clamp_min(1e-300)).max()))
    er=math.sqrt(err/den);o=u.V.T@u.V;o.diagonal().sub_(1);orth=float(o.norm()/math.sqrt(u.dim));del o
    return dict(eigen_action_error=er,max_eigenpair_relative_residual=maxpair,orthogonality_error=orth,L_min=float(u.lam[0]),lower_bound=u.lam_lower,beta=u.beta,pass_=er<1e-12 and maxpair<1e-12 and orth<1e-12 and float(u.lam[0])>=u.lam_lower*(1-1e-12))

