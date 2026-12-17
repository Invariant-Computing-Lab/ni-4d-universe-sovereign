"""Local falsification only. No network, GPU, model weights, or production submission."""
from pathlib import Path
import math,json,time,torch
from torch import nn
from torch.nn import functional as F
from step2_v31_audit import load_sealed,digest,metrics
from step2_v2_core import geometry,geometry_holdout,contract
from universe_4d_pure_core import Universe,eye,rotations,rand
from test_detached_client import tests as detached_tests
D=torch.float64
ROOT=Path(__file__).resolve().parent
LOCKS={'universe_4d_pure_core.py':'384b78ff3a1e8afbcf19f8fb0d0441db4203f078306ec56370f2da689f18623d','original/Natura_M2_Weil_45dps_Reconstruction.py':'9519c3e8c9527653295e8dc0d1a6915d90285d38435f49fd973908896b8ce58c','step2_v31_audit.py':'3404d165fd22c8f464ebb4cdd9a89436f33532fc585cd03b01e6f0871106da8b','LOCAL_CORE_FIXTURE.safetensors':'af28a36b5b2de8f2aa9485229d94ab09407d6aa953343552dc1832ded4f704ef'}
def locks():
    a={k:digest(ROOT/k) for k in LOCKS};assert a==LOCKS;return a

def rel(a,b):return float((a-b).norm()/b.norm().clamp_min(1e-300))
def energy_error(x,B):
    return float(((x*contract(x,B)).sum(-1).abs()/(x.norm(dim=-1)**3*B.norm()).clamp_min(1e-300)).max())
def rk4(x,f,dt):
    a=f(x);b=f(x+dt*.5*a);c=f(x+dt*.5*b);d=f(x+dt*c);return x+(dt/6)*(a+2*b+2*c+d)
from cayley_v12 import cayley_step,rollout_a

def a1(sealed):
    ev,Q=torch.linalg.eigh(sealed.M[0]);ev[0]=-ev[0];m=(Q*ev)@Q.T;v=Q[:,0];chol,info=torch.linalg.cholesky_ex(m)
    try:Universe(sealed.grid,sealed.A,m,sealed.section,sealed.gamma,sealed.nu,sealed.kappa,False);error=None
    except ValueError as e:error=str(e)
    return dict(min_eigenvalue=float(ev[0]),quadratic_energy=float(v@m@v),cholesky_info=int(info),universe_error=error,pass_=int(info)!=0 and float(v@m@v)<0 and error=='nonpositive Weil metric')

@torch.no_grad()
def a2(sealed,A):
    g=sealed.grid;I=eye(4,A.device);R=rand(A.shape,712,A.device);R=R/R.norm(dim=(-1,-2),keepdim=True);out={}
    for name,links in [('canonical',A),('flat',I.expand_as(A)),('eps_0.05',A+.05*R),('eps_0.25',A+.25*R),('scale_1.25',1.25*A)]:
        u=Universe(g,links,sealed.M,sealed.section,sealed.gamma,sealed.nu,sealed.kappa,False);L=u.L(eye(u.dim,u.device)).T
        err=rel(L,L.T);sym=(L+L.T)*.5;lo=float(torch.linalg.eigvalsh(sym)[0]);bound=(sum(2-2*math.cos(math.pi/(q+1)) for q in g.shape)+sealed.gamma)*u.m_min
        out[name]=dict(round_trip_max_error=float((links@links.transpose(-1,-2)-I).abs().max()),relative_self_adjoint_error=err,L_min=lo,lam_lower=bound,lower_bound_broken=lo<bound,non_self_adjoint=err>=1e-12)
    out['pass_']=all(out[k]['round_trip_max_error']>0.05 for k in ('eps_0.05','eps_0.25','scale_1.25')) and out['scale_1.25']['lower_bound_broken']
    out['identity']='Reverse links are A^T for every A; L_xy=-S_x A_xy S_y and L_yx=L_xy^T. Symmetry holds independently of orthogonality.'
    return out

def sym3(T):return sum(T.permute(p) for p in [(0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)])/6
@torch.no_grad()
def a0_a3(B,lam,nu,z,physics,stress=False):
    x=z[:16].contiguous();print('A0 start',float(x.norm(dim=-1).max()),float(B.norm()),flush=True)
    a0={'physics':physics,'energy_on_test':energy_error(z,B),'inviscid':rollout_a(x,B,lam,0.),'viscous':rollout_a(x,B,lam,nu),'inviscid_dt_0.005':rollout_a(x,B,lam,0.,dt=.005),'viscous_dt_0.005':rollout_a(x,B,lam,nu,dt=.005)}
    p=physics;th=1e-11
    a0['pass_']=p['pass_'] and max(p['tensor_energy_error_fp64'],a0['energy_on_test'])<1e-13 and max(p['tensor_gauge_error'],p['chart_gauge_error'])<1e-12 and all(not a0[k]['blew_up'] and a0[k]['max_relative_energy_drift']<th for k in ('inviscid','inviscid_dt_0.005')) and all(not a0[k]['blew_up'] and a0[k]['max_step_energy_increase_over_initial']<1e-12 for k in ('viscous','viscous_dt_0.005'))
    a3={};v=x[:1];direction=v[0]/v[0].norm();S=-torch.einsum('i,j,k->ijk',direction,direction,direction);S=S/S.norm();T=sym3(rand(B.shape,719,B.device));T=T/T.norm()
    for kind,pert in [('aligned',S),('random',T)]:
        for eps in (.05,.2):
            bad=B+eps*B.norm()*pert;xx=v if kind=='aligned' else x
            r=rollout_a(xx,bad,lam,0.,dt=.05,bad=True)
            fine=rollout_a(xx,bad,lam,0.,dt=.005,bad=True) if kind=='aligned' and eps==.2 and float(B.norm())>10 else None
            rk=rollout_a(xx,bad,lam,0.,dt=.05 if float(B.norm())<=10 else .005,method='rk4') if kind=='aligned' else None
            a3[f'{kind}_{eps}']=dict(relative_perturbation=float((bad-B).norm()/B.norm()),energy_error=energy_error(xx,bad),rollout=r,cayley_fine_step=fine,rk4=rk,rk4_blew_up=bool(rk and rk['blew_up'] and (rk['ieee_inf'] or rk['first_ratio_gt_1e6'] is not None)),rk4_blowup_step=rk['blowup_step'] if rk else None)
    a3['pass_']=all(v['energy_error']>=1e-13 and (v['rollout']['blew_up'] or v['rollout']['max_energy_ratio']>1.20) for v in a3.values()) and a3['aligned_0.2']['rollout']['blew_up'] and a3['aligned_0.2']['rk4_blew_up']
    return a0,a3

def section_a(sealed,frames,aud,A,states,a2_fn=a2):
    f=frames['canonical'];a0,a3=a0_a3(f['B'],f['lam'],f['nu'],states[0].double()@f['chart'],aud['canonical'])
    return dict(A0=a0,A1=a1(sealed),A2=a2_fn(sealed,A),A3=a3)

class Sovereign(nn.Module):
    def __init__(self,B,lam,z_train):
        super().__init__();n=len(lam);self.n=n;self.register_buffer('B0',B);self.register_buffer('lam',lam);i,j=torch.triu_indices(n,n,1);self.register_buffer('i',i);self.register_buffer('j',j)
        self.W=nn.Parameter(torch.zeros(n,len(i),dtype=B.dtype));self.R=nn.Parameter(torch.zeros(len(i),dtype=B.dtype));self.gamma=nn.Parameter(torch.full((n,),-4.,dtype=B.dtype));dt0=.05;q=dt0/.25;self.dt_raw=nn.Parameter(torch.tensor(math.log(q/(1-q)),dtype=B.dtype));self._cached=None
        # z_train: [5, train tokens, n]; physical time differences, not token adjacency.
        with torch.no_grad():
            z=z_train.to(device=B.device,dtype=B.dtype)
            src=z[:-1].reshape(-1,n);delta=(z[1:]-z[:-1]).square().mean().sqrt()
            rms=contract(src,B).square().mean().sqrt()
            alpha=min(1.,.10*float(delta)/max(float(rms),1e-12))
            if not math.isfinite(alpha) or alpha<=0:raise ValueError('nonpositive train-only alpha target')
            self.alpha_raw=nn.Parameter(B.new_tensor(math.log(math.expm1(alpha))))
    def operator(self):
        W=self.W.new_zeros(self.n,self.n,self.n);W[:,self.i,self.j]=self.W;W[:,self.j,self.i]=-self.W
        R=self.R.new_zeros(self.n,self.n);R[self.i,self.j]=self.R;R[self.j,self.i]=-self.R
        return F.softplus(self.alpha_raw)*self.B0+W,R,F.softplus(self.gamma)*self.lam,.25*torch.sigmoid(self.dt_raw)
    def forward(self,x):
        B,R,d,dt=self.operator() if self._cached is None else self._cached
        return cayley_step(x,B,R,d,dt)[0]
    @torch.no_grad()
    def freeze_eval(self):self._cached=self.operator()

class MatchedMLP(nn.Module):
    # Residual affine-SiLU-affine. Last hidden neuron partially connected when
    # dense widths cannot give the exact integer DOF. No inert padded parameters.
    def __init__(self,n,p):
        super().__init__();h=math.ceil((p-n)/(2*n+1));self.up=nn.Linear(n,h,dtype=D);self.bias=nn.Parameter(torch.zeros(n,dtype=D));q=p-(n+1)*h-n;assert 0<q<=h*n
        self.down=nn.Parameter(torch.zeros(q,dtype=D));self.h=h;self.n=n
        self.register_buffer('ids',torch.randperm(h*n,generator=torch.Generator().manual_seed(101))[:q])
    def forward(self,x):
        w=x.new_zeros(self.h*self.n).scatter(0,self.ids,self.down).view(self.h,self.n);return x+F.silu(self.up(x))@w+self.bias
class MatchedQuadratic(nn.Module):
    def __init__(self,n,p):
        super().__init__();i,j=torch.triu_indices(n,n);self.register_buffer('i',i);self.register_buffer('j',j);q=p-n*n-n;self.q=nn.Parameter(torch.zeros(q,dtype=D));self.lin=nn.Parameter(torch.zeros(n,n,dtype=D));self.bias=nn.Parameter(torch.zeros(n,dtype=D));self.n=n;self.m=len(i);self.register_buffer('ids',torch.randperm(self.m*n,generator=torch.Generator().manual_seed(102))[:q]);assert len(self.ids)==q
    def forward(self,x):
        w=x.new_zeros(self.m*self.n).scatter(0,self.ids,self.q).view(self.m,self.n);return x+x@self.lin+(x[:,self.i]*x[:,self.j])@w+self.bias

def modal_states(states,chart,scale):return torch.stack([x.double()@chart/scale for x in states])
@torch.no_grad()
def long_rollout(model,x):
    initial=x.square().sum(-1);out={};alive=torch.ones(len(x),dtype=torch.bool,device=x.device)
    for t in range(1,501):
        x=model(x);e=x.square().sum(-1);alive &= torch.isfinite(e)
        if t in (50,200,500):
            ratios=e[alive]/initial[alive];out[str(t)]=dict(finite_fraction=float(alive.double().mean()),median_energy_ratio=float(ratios.median()) if len(ratios) else None,max_energy_ratio=float(ratios.max()) if bool(alive.all()) else 'INF',median_scope='finite survivors only')
    return out
@torch.no_grad()
def accuracy(m,z):
    one=m(z[:-1].flatten(0,1));x=z[0]
    for _ in range(4):x=m(x)
    return dict(one_step=metrics(one,z[1:].flatten(0,1)),four_step=metrics(x,z[4]))


if __name__=='__main__':
    raise SystemExit('Run test_publication.py A, B, stiff; then finalize_local.py.')
