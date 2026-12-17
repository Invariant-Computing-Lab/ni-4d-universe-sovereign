"""Shared activation-optimal MoE + live projected M4. No dense teacher fallback."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from universe_4d_pure_core import Universe,polar,eye,rotations
from step2_v31_audit import audit_spectrum
DT=torch.float64

def route(logits,k,norm):
    p=(logits if logits.dtype==torch.float64 else logits.float()).softmax(-1);w,i=p.topk(k,dim=-1)
    if norm:w=w/w.sum(-1,keepdim=True)
    return i,w.to(logits.dtype)

def groups(i):
    # One host sync for active expert list; no per-token weight expansion.
    flat=i.flatten();order=flat.argsort();ids,counts=flat[order].unique_consecutive(return_counts=True)
    start=0
    for e,n in zip(ids.tolist(),counts.tolist()):
        pos=order[start:start+n];start+=n;yield e,pos//i.shape[-1],pos

def raw_expert(x,g,u,d):return (F.silu(x@g.T)*(x@u.T))@d.T

@torch.no_grad()
def activation_compile(raw,x,idx,w_route,r_in,r_out):
    """FP64 frequency-weighted shared basis, expert conditional ridge, output compensation."""
    x=x.double();w_route=w_route.double();d=x.shape[1];h=raw['g'].shape[1];dev=x.device
    C=x.T@x/len(x);eps=1e-4*float(C.trace())/d;C_reg=C+eps*eye(d,dev)
    ev,Q=torch.linalg.eigh(C_reg);S=(Q*ev.sqrt())@Q.T;Si=(Q*ev.rsqrt())@Q.T
    gram=torch.zeros_like(C);output=torch.zeros_like(C);counts=[0]*len(raw['g']);routes={e:(rows,pos) for e,rows,pos in groups(idx)};total=idx.numel()
    wf=w_route.flatten()
    for e,(rows,pos) in routes.items():
        g=raw['g'][e].double();u=raw['u'][e].double();dn=raw['d'][e].double();counts[e]=len(rows)
        gram+=(len(rows)/total)*(g.T@g+u.T@u)
        z=x[rows];y=raw_expert(z,g,u,dn)*wf[pos,None];output+=y.T@y
    ev,V=torch.linalg.eigh(S@gram@S);din,_=torch.linalg.qr(Si@V[:,-r_in:],mode='reduced')
    eo,O=torch.linalg.eigh(output);dout=O[:,-r_out:].T.contiguous()
    gu=[];down=[];comp=[]
    for e in range(len(raw['g'])):
        g=raw['g'][e].double();u=raw['u'][e].double();dn=raw['d'][e].double();Wgu=torch.cat((g,u),0).T;prior=dn.T@dout.T
        rows=routes[e][0] if e in routes else idx.new_empty(0);n=len(rows);z=x[rows]
        # Projected normal equations, algebraically identical to forming full C_e.
        q=z@din;trace=float(z.square().sum())/max(n,1)/d;alpha=min(1.,n/64.)
        Ce_ridge=1e-3*trace;A=alpha*(q.T@q/max(n,1)+Ce_ridge*eye(r_in,dev))+(1-alpha)*(din.T@C_reg@din)
        rhs=alpha*(q.T@(z@Wgu)/max(n,1)+Ce_ridge*(din.T@Wgu))+(1-alpha)*(din.T@C_reg@Wgu)
        cgu=torch.linalg.solve(A+max(1e-18,1e-5*float(A.trace())/r_in)*eye(r_in,dev),rhs);gu.append(cgu)
        if n:
            gh,uh=(q@cgu).chunk(2,-1);hh=F.silu(gh)*uh;target=raw_expert(z,g,u,dn)@dout.T
            H=hh.T@hh/n;cd=torch.linalg.solve(H+max(1e-18,1e-3*float(H.trace())/h)*eye(h,dev),hh.T@target/n)
            beta=min(1.,n/128.);cd=beta*cd+(1-beta)*prior
            comp.append(dict(expert=e,count=n,prior_error=float((hh@prior-target).norm()),compensated_error=float((hh@cd-target).norm())))
        else:cd=prior;comp.append(dict(expert=e,count=0,prior_error=None,compensated_error=None))
        down.append(cd)
    data=dict(Din=din,Dout=dout,gu=torch.stack(gu),down=torch.stack(down))
    return data,dict(epsilon=eps,input_energy=float(ev[-r_in:].sum()/ev.sum()),output_energy=float(eo[-r_out:].sum()/eo.sum()),routed_counts=counts,din_orthogonality_error=float((din.T@din-eye(r_in,dev)).abs().max()),r_in=r_in,r_out=r_out,hidden_width=h,compensation=comp)

@torch.no_grad()
def geometry(sealed,train,hold,flow):
    """Train and holdout lists of actual decoder-layer input states, 4 consecutive."""
    g=sealed.grid;d=train[0].shape[-1];E=sealed.V[:,:d];dev=E.device
    def accum(states):
        C=torch.zeros(len(g.edges),4,4,dtype=DT,device=dev);base=0.
        for x,y in zip(states[:-1],states[1:]):
            for a,b in zip(x.split(64),y.split(64)):
                p=(a.double().to(E.device)@E.T).reshape(-1,g.size,4);q=(b.double().to(E.device)@E.T).reshape_as(p)
                for left,right in ((p[:,g.x],q[:,g.y]),(q[:,g.x],p[:,g.y])):
                    C+=torch.bmm(left.permute(1,2,0),right.permute(1,0,2));base+=float((left.square().sum()+right.square().sum())/2)
        return C,base
    C,base=accum(train);H,hbase=accum(hold);A=polar(C);I=eye(4,dev)
    report=dict(train_Q_identity=base-float(C.diagonal(dim1=-2,dim2=-1).sum()),train_Q_compiled=base-float((A*C).sum()),holdout_Q_identity=hbase-float(H.diagonal(dim1=-2,dim2=-1).sum()),holdout_Q_compiled=hbase-float((A*H).sum()),holonomy_rms=float((g.holonomy(A)-I).square().mean().sqrt()),orthogonality_error=float((A.transpose(-1,-2)@A-I).abs().max()))
    frames={};audits={};G=rotations(g.size,4,.7,2026,dev);G[::3,:,0]*=-1
    for mode,links in [('canonical',A),('ablation_flat',I.expand_as(A).clone())]:
        section=g.smooth_section(links,sealed.section[0]);u=Universe(g,links,sealed.M,section,sealed.gamma,sealed.nu,sealed.kappa,True);u.smooth_delta=sealed.smooth_delta;u.smooth_steps=sealed.smooth_steps;u.update_bounds()
        spec=audit_spectrum(u);B=modal_tensor(u,flow);lam=u.lam[:flow].clone();phi=u.V[:,:flow].clone();chart=E.T@phi
        ug=u.gauge(G,spectrum=False,transport_basis=True);Bg=modal_tensor(ug,flow);Eg=u.gauge_transform(E.T.contiguous(),G).T;cg=Eg.T@ug.V[:,:flow];del ug
        v=torch.Generator(device=dev).manual_seed(2027);v=torch.randn(64,flow,device=dev,dtype=DT,generator=v);bv=contract(v,B);energy=float(((v*bv).sum(-1).abs()/(v.norm(dim=-1)**3*B.norm()).clamp_min(1e-300)).max());gerr=float((Bg-B).norm()/B.norm().clamp_min(1e-300));chart_err=float((cg-chart).norm()/chart.norm().clamp_min(1e-300))
        # BF16 contractions are measured separately; they cannot be certified at 1e-13.
        vb=v.bfloat16();bb=B.bfloat16();bvb=contract(vb,bb).double();runtime_energy=float(((vb.double()*bvb).sum(-1).abs()/(vb.double().norm(dim=-1)**3*bb.double().norm()).clamp_min(1e-300)).max())
        direct=u.modal_B(v,v,flow,flow);tensor_extract=float((direct-bv).norm()/direct.norm().clamp_min(1e-300));stored=contract(v,B.bfloat16().double());stored_energy=float(((v*stored).sum(-1).abs()/(v.norm(dim=-1)**3*B.bfloat16().double().norm()).clamp_min(1e-300)).max());frames[mode]=dict(B=B,lam=lam,chart=chart,chart_gauge=cg,B_gauge=Bg,nu=u.nu,beta2=u.beta2,section=section,phi=phi)
        audits[mode]=dict(**spec,tensor_energy_error_fp64=energy,tensor_extraction_relative_error=tensor_extract,stored_bf16_tensor_energy_fp64=stored_energy,tensor_gauge_error=gerr,chart_gauge_error=chart_err,bf16_contraction_energy_error=runtime_energy,nonzero_B_norm=float(B.norm()))
        del u
    return frames,report,audits,A

@torch.no_grad()
def modal_tensor(u,n):
    # B[a,b,c] = <phi_c,B(phi_a,phi_b)>; skew in b,c follows V3.1 edge law.
    I=eye(n,u.device);out=[]
    for a in range(n):out.append(u.modal_B(I[a:a+1].expand(n,-1),I,n,n))
    B=torch.stack(out);err=float((B+B.transpose(1,2)).norm()/B.norm().clamp_min(1e-300))
    if err>1e-12:raise RuntimeError('V3.1 modal skew identity failed')
    return ((B-B.transpose(1,2))*.5).contiguous()

def contract(v,B):
    n=v.shape[-1];m=(v@B.reshape(n,n*n)).reshape(-1,n,n);return torch.bmm(v.reshape(-1,1,n),m).squeeze(1)

def modal_delta(v0,B,half,decay,dt):
    # BF16 contraction; FP32 norm/retraction reductions avoid BF16 cancellation.
    # Include the cross term for the actual finite-precision contraction, not just
    # the exact-arithmetic identity v·B(v,v)=0. No alteration to B.
    v=v0*half;bv=contract(v,B);dtype=v.dtype
    acc=torch.float64 if dtype==torch.float64 else torch.float32
    vv=v.to(acc);bb=bv.to(acc);t=dt.to(acc);w=vv-t*bb
    vn=vv.norm(dim=-1,keepdim=True);wn=w.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    r=vn/wn
    rm=(2*t*(vv*bb).sum(-1,keepdim=True)-t.square()*bb.square().sum(-1,keepdim=True))/(wn*(wn+vn).clamp_min(1e-12))
    # The stable difference is algebraically the retracted, half-damped step minus v0.
    delta=v0.to(acc)*decay.to(acc)+(vv*rm-t*r*bb)*half.to(acc)
    return delta.to(dtype)

def flow_delta(x,Pin,Pout,B,half,decay,dt):
    return modal_delta(x@Pin,B,half,decay,dt)@Pout

class MoE(nn.Module):
    """HF 4.48.3 sparse MLP interface: returns delta, router_logits; outer decoder owns residual."""
    def __init__(self,mode,t,k,norm,train=False):
        super().__init__();self.mode=mode;self.k=k;self.norm=norm
        for name,value in t.items():
            if train and name in ('Din','Dout','gu','down','Pout'):self.register_parameter(name,nn.Parameter(value.contiguous()))
            else:self.register_buffer(name,value.to(torch.bfloat16).contiguous() if train else value.contiguous())
    def forward(self,x):
        shape=x.shape;x=x.reshape(-1,shape[-1]);logits=x@self.router.T;i,w=route(logits,self.k,self.norm);return self.dispatch(x,i,w).reshape(shape),logits
    @torch.no_grad()
    def prepare_fused(self):
        if self.mode not in ('canonical','ablation_flat'):return self
        if any(p.requires_grad for p in self.parameters()):raise RuntimeError('fusion is inference only')
        for name,value in [('Din_all',torch.cat((self.Din,self.Pin),dim=1).contiguous()),('Dout_all',torch.cat((self.Dout,self.Pout),dim=0).contiguous()),('B_flat',self.B.reshape(self.B.shape[0],-1).contiguous()),('half_f32',self.half_decay.float()),('dt_f32',self.dt_flow.float())]:
            self.register_buffer(name,value,persistent=False)
        return self
    def modal_delta_fast(self,v0,B_flat=None):
        n=v0.shape[-1];v=v0*self.half_decay
        bv=torch.bmm(v.unsqueeze(1),(v@(self.B_flat if B_flat is None else B_flat)).view(-1,n,n)).squeeze(1)
        vf=v.float();wf=vf-self.dt_f32*bv.float()
        r=torch.linalg.vector_norm(vf,dim=-1,keepdim=True)/torch.linalg.vector_norm(wf,dim=-1,keepdim=True).clamp_min(1e-12)
        return (wf*(r*self.half_f32)-v0.float()).to(v.dtype)
    def dispatch(self,x,i,w,pregrouped=None,use_fused=True,nonlinear=True):
        fused=use_fused and hasattr(self,'Din_all')
        if self.mode in ('raw','svd'):z=x;out=torch.zeros_like(x)
        elif fused:
            ri=self.Din.shape[1];ro=self.Dout.shape[0];n=self.Pin.shape[1]
            z,v0=(x@self.Din_all).split((ri,n),dim=-1)
            out_all=x.new_zeros((len(x),ro+n));out=out_all[:,:ro]
        else:z=x@self.Din;out=x.new_zeros((len(x),self.Dout.shape[0]))
        w_flat=w.flatten()
        for e,rows,pos in (groups(i) if pregrouped is None else pregrouped):
            a=z if len(x)==1 else z[rows]
            if self.mode=='raw':y=raw_expert(a,self.g[e],self.u[e],self.d[e])
            elif self.mode=='svd':
                def f(a,p):return (a@getattr(self,p+'R')[e])@getattr(self,p+'L')[e]
                y=f(F.silu(f(a,'g'))*f(a,'u'),'d')
            else:
                g,u=(a@self.gu[e]).chunk(2,-1);y=(F.silu(g)*u)@self.down[e]
            if len(x)==1:out.add_(y*w_flat[pos,None])
            else:out.index_add_(0,rows,y*w_flat[pos,None])
        if fused:
            out_all[:,ro:]=self.modal_delta_fast(v0,None if nonlinear else torch.zeros_like(self.B_flat))
            return out_all@self.Dout_all
        if self.mode not in ('raw','svd'):
            out=out@self.Dout
            if self.mode!='ablation_static':out=out+flow_delta(x,self.Pin,self.Pout,self.B if nonlinear else torch.zeros_like(self.B),self.half_decay,self.decay,self.dt_flow)
        return out

@torch.no_grad()
def attach_flow(data,frame,x,i,w,Y_teacher):
    """Train-only ambient modal ridge, independent of learned Din/Dout."""
    x=x.double();i=i.to(x.device);w=w.to(x.device).double();Y_teacher=Y_teacher.to(x.device).double()
    p_raw=frame['chart'];v_raw=x@p_raw;rms=float(v_raw.square().sum(-1).mean().sqrt());scale=1./max(rms,1e-12);p=p_raw*scale;v0=v_raw*scale
    b_rms=float(contract(v0,frame['B']).square().sum(-1).mean().sqrt());dt=min(.5,.25/max(b_rms,1e-6));dt_t=torch.tensor(dt,dtype=DT,device=x.device);half=torch.exp(-.5*dt*frame['nu']*frame['lam']);decay=torch.expm1(-dt*frame['nu']*frame['lam'])
    init=MoE('ablation_static',data,i.shape[-1],True);pred=init.dispatch(x,i,w);res=Y_teacher-pred
    phi=modal_delta(v0,frame['B'],half,decay,dt_t);G=phi.T@phi;n=p.shape[1];reg=.05*float(G.trace())/n
    if not math.isfinite(reg) or reg<=0:raise RuntimeError('degenerate M4 ridge features')
    pout=torch.linalg.solve(G+reg*eye(n,x.device),phi.T@res)
    data.update(Pin=p,Pout=pout,B=frame['B'],half_decay=half,decay=decay,dt_flow=dt_t)
    pg=frame['chart_gauge']*scale;vg=x@pg;bg=float(contract(vg,frame['B_gauge']).square().sum(-1).mean().sqrt());dtg=min(.5,.25/max(bg,1e-6))
    return dict(scale=scale,dt_flow=dt,dt_gauge=dtg,Pin_exact=p,Pin_gauge=pg,report=dict(v_raw_rms=rms,v0_rms=float(v0.square().sum(-1).mean().sqrt()),b_rms=b_rms,dt_flow=dt,ridge_reg=reg,ridge_readout_norm=float(pout.norm()),ridge_residual_before=float(res.norm()),ridge_residual_after=float((res-phi@pout).norm()),ridge_outside_dout_norm=float((pout-(pout@data['Dout'].T)@data['Dout']).norm()),pin_gauge_error=float((pg-p).norm()/p.norm().clamp_min(1e-300)),dt_gauge_error=abs(dt-dtg)))


def optimizer_groups(mods):
    groups=[]
    for names,lr in [(('gu','down'),6e-5),(('Din','Dout'),1.5e-5),(('Pout',),1.5e-4)]:
        params=[getattr(m,n) for m in mods for n in names if isinstance(getattr(m,n,None),nn.Parameter)]
        if params:groups.append(dict(params=params,lr=lr))
    return groups

def save_modules(modules,path):
    from safetensors.torch import save_file
    save_file({f'{i}.{k}':v.detach().cpu().contiguous() for i,m in enumerate(modules) for k,v in m.state_dict().items()},str(path))

def load_modules(path,mode,k,norm,device):
    from safetensors.torch import load_file
    t=load_file(str(path),device=str(device));return [MoE(mode,{n.split('.',1)[1]:v for n,v in t.items() if n.startswith(f'{i}.')},k,norm).eval().prepare_fused() for i in range(4)]

@torch.no_grad()
def svd_compile(raw,x,r,idx=None):
    """Per-matrix activation-weighted truncated SVD via exact FP64 Gram eigensolve.
    Down input covariance uses real routed intermediate activations (never random probes).
    """
    x=x.double()
    def roots(z):
        C=z.T@z/max(1,len(z));eps=max(1e-18,1e-6*float(C.trace())/C.shape[0]);ev,Q=torch.linalg.eigh(C+eye(C.shape[0],C.device)*eps);return (Q*ev.sqrt())@Q.T,(Q*ev.rsqrt())@Q.T
    S,Si=roots(x);t={}
    for p in ('g','u','d'):
        aa=[];bb=[]
        for e,W in enumerate(raw[p]):
            W=W.double();s,si=S,Si
            if p=='d':
                if idx is None:raise ValueError('routed expert activation indices required for down SVD')
                z=x[(idx==e).any(-1)];mid=F.silu(z@raw['g'][e].double().T)*(z@raw['u'][e].double().T);s,si=roots(mid)
            A=W@s;v,V=torch.linalg.eigh(A@A.T if A.shape[0]<=A.shape[1] else A.T@A);U=V[:,-r:]
            if A.shape[0]<=A.shape[1]:R=A.T@U;L=U.T
            else:R=U;L=U.T@A.T
            aa.append((si@R).bfloat16());bb.append(L.bfloat16())
        t[p+'R']=torch.stack(aa);t[p+'L']=torch.stack(bb)
    return t

@torch.no_grad()
def geometry_holdout(sealed,A,states):
    g=sealed.grid;E=sealed.V[:,:states[0].shape[-1]];q0=q1=0.
    for x,y in zip(states[:-1],states[1:]):
        for a,b in zip(x.split(64),y.split(64)):
            p=(a.double().to(E.device)@E.T).reshape(-1,g.size,4);q=(b.double().to(E.device)@E.T).reshape_as(p)
            for left,right in ((p[:,g.x],q[:,g.y]),(q[:,g.x],p[:,g.y])):
                q0+=float((left-right).square().sum()/2);tr=torch.matmul(A,right.unsqueeze(-1)).squeeze(-1);q1+=float((left-tr).square().sum()/2)
    return dict(holdout_Q_identity=q0,holdout_Q_compiled=q1)
