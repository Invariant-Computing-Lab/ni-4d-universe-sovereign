import torch
from step2_v2_core import contract

def cayley_step(x,B,R,d,dt,diagnostic=False):
    n=x.shape[-1];I=torch.eye(n,device=x.device,dtype=x.dtype)
    def solve(z):
        A=(z@B.reshape(n,n*n)).reshape(-1,n,n)-R+torch.diag(d)
        K=I+.5*dt*A.transpose(-1,-2)
        if diagnostic:
            if not bool(torch.isfinite(K).all()):return None,dict(reason='nonfinite_matrix')
            lo=float(torch.linalg.eigvalsh((K+K.transpose(-1,-2))*.5).min())
            if lo<=0:return None,dict(reason='symmetric_part_nonpositive',min_symmetric_eigenvalue=lo)
            y,info=torch.linalg.solve_ex(K,x.unsqueeze(-1),check_errors=False)
            if bool((info!=0).any()):return None,dict(reason='solve_info_nonzero',info_max=int(info.abs().max()))
            if not bool(torch.isfinite(y).all()):return None,dict(reason='nonfinite_solve')
            return y.squeeze(-1),None
        return torch.linalg.solve(K,x.unsqueeze(-1)).squeeze(-1),None
    m1,err=solve(x)
    if err:return None,dict(stage='predictor',**err)
    m,err=solve(m1)
    if err:return None,dict(stage='corrector',**err)
    return 2*m-x,None

@torch.no_grad()
def rollout_a(x,B,lam,nu,steps=2000,dt=.05,method='cayley',bad=False):
    base=x.square().sum(-1);prev=base.clone();max_ratio=1.;max_increase=0.;max_drift=0.;first_threshold=None;stop=None;failure=None;ieee_inf=False
    R=B.new_zeros(B.shape[0],B.shape[0]);d=nu*lam
    for j in range(1,steps+1):
        if method=='rk4':
            f=lambda z:-contract(z,B)-z*d
            a=f(x);b=f(x+dt*.5*a);c=f(x+dt*.5*b);q=f(x+dt*c);x=x+(dt/6)*(a+2*b+2*c+q)
            ieee_inf=any(bool(torch.isinf(v).any()) for v in (a,b,c,q,x))
        else:
            x,err=cayley_step(x,B,R,d,dt,diagnostic=bad)
            if err:stop=j;failure=err;break
        e=x.square().sum(-1);ieee_inf=ieee_inf or bool(torch.isinf(e).any())
        if not bool(torch.isfinite(e).all()):stop=j;failure=dict(reason='nonfinite_energy_or_state',ieee_inf=ieee_inf);break
        ratio=e/base;max_ratio=max(max_ratio,float(ratio.max()));max_drift=max(max_drift,float((ratio-1).abs().max()));max_increase=max(max_increase,float(((e-prev)/base).max()));prev=e
        if first_threshold is None and max_ratio>1e6:first_threshold=j
        if bad and method=='cayley' and first_threshold is not None:stop=j;failure=dict(reason='energy_ratio_gt_1e6');break
    return dict(method=method,dt=dt,nu=nu,requested_steps=steps,completed_steps=j if stop is None else j-1,blew_up=stop is not None,blowup_step=stop,failure=failure,ieee_inf=ieee_inf,nonfinite_kind=('INF' if ieee_inf else ('NaN_after_overflow' if failure and failure.get('reason')=='nonfinite_energy_or_state' and first_threshold is not None else None)),max_energy_ratio='INF' if ieee_inf else max_ratio,last_finite_max_energy_ratio=max_ratio,first_ratio_gt_1e6=first_threshold,max_relative_energy_drift=max_drift,max_step_energy_increase_over_initial=max_increase,final_energy_ratio=None if stop else float((prev/base).median()),scope='Finite-step numerical result; pole or threshold is not IEEE infinity or continuous singularity.')
