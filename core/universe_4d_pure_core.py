"""Finite 3+1-dimensional coupled gauge/Weil nonlinear field.
All floating tensor algebra is float64 on the selected device. No model weights.
The M4-shaped certificate is proved for THIS finite bilinear system, not NS.
"""
from __future__ import annotations
import itertools, math
import torch
from safetensors.torch import save_file, load_file
DT=torch.float64


def norm(x): return torch.linalg.vector_norm(x)
def rel(x,y): return float(norm(x-y)/norm(y).clamp_min(1e-300))
def scalar(x): return float(x)
def eye(n,device): return torch.eye(n,dtype=DT,device=device)
def rand(shape,seed,device):
    return torch.randn(shape,generator=torch.Generator(device='cpu').manual_seed(seed),dtype=DT).to(device)
def rotations(n,r,scale,seed,device):
    x=rand((n,r,r),seed,device); return torch.matrix_exp(scale*(x-x.transpose(-1,-2))/math.sqrt(r))
def polar(x):
    u,_,vh=torch.linalg.svd(x,full_matrices=False);return u@vh

class Lattice:
    """Free block B = all n^3 sites; exterior nearest neighbors fixed to zero."""
    def __init__(self,n=4,device='cpu'):
        self.shape=(n,n,n) if isinstance(n,int) else tuple(n); self.n=self.shape[0]; self.device=torch.device(device); self.sites=list(itertools.product(*(range(k) for k in self.shape)));self.size=len(self.sites)
        lookup={p:i for i,p in enumerate(self.sites)};edges=[];lookup_e={};plaquettes=[]
        for i,p in enumerate(self.sites):
            for axis in range(3):
                q=list(p);q[axis]+=1;q=tuple(q)
                if q in lookup:
                    j=lookup[q];lookup_e[i,j]=len(edges);edges.append((i,j))
        for i,p in enumerate(self.sites):
            for a,b in itertools.combinations(range(3),2):
                q=list(p);q[a]+=1;v=list(p);v[b]+=1;w=q.copy();w[b]+=1
                if all(tuple(k) in lookup for k in (q,v,w)):
                    j,k,l=(lookup[tuple(k)] for k in (q,v,w));plaquettes.append([lookup_e[i,j],lookup_e[j,l],lookup_e[k,l],lookup_e[i,k]])
        self.edges=torch.tensor(edges,device=device,dtype=torch.long);self.x,self.y=self.edges.T
        self.plaquettes=torch.tensor(plaquettes,device=device,dtype=torch.long)
        self.d_B=max(min(min(c+1,k-c) for c,k in zip(p,self.shape)) for p in self.sites);self.lambda_B=1/(self.size*self.d_B)
        self.ghost_edges=6*self.size-2*len(edges)
        coords=torch.tensor(self.sites,dtype=DT,device=device)
        self.axis=(coords[self.y]-coords[self.x]).argmax(-1)

        ni=torch.zeros((self.size,6),dtype=torch.long); ei=torch.zeros_like(ni); rev=torch.zeros_like(ni,dtype=torch.bool); mask=torch.zeros_like(rev); count=[0]*self.size
        for e,(x,y) in enumerate(edges):
            for i,j,t in ((x,y,False),(y,x,True)):
                k=count[i];count[i]+=1;ni[i,k]=j;ei[i,k]=e;rev[i,k]=t;mask[i,k]=True
        self.ni=ni.to(device);self.ei=ei.to(device);self.rev=rev.to(device);self.mask=mask.to(device)
        self.derivative_sign=self.mask.to(DT)*torch.where(self.rev,-.5,.5)
    def links(self,A):
        a=A[self.ei];return torch.where(self.rev[...,None,None],a.transpose(-1,-2),a)*self.mask[...,None,None]
    def transport(self,z,links):
        return torch.einsum('skij,...skj->...si',links,z[...,self.ni,:])
    def smooth_section(self,A,root):
        r=len(root);root=root/norm(root)
        edges=self.edges.cpu().tolist();adj=[[] for _ in self.sites]
        for e,(x,y) in enumerate(edges):adj[x].append((y,e,True));adj[y].append((x,e,False))
        links=A.detach().cpu();a=torch.empty((self.size,r),dtype=DT);a[0]=root.cpu();visited={0};queue=[0]
        for x in queue:
            for y,e,rev in adj[x]:
                if y not in visited:
                    a[y]=(links[e].T if rev else links[e])@a[x];visited.add(y);queue.append(y)
        a=a.to(self.device);links=self.links(A)
        for _ in range(8):
            a=.5*a+self.transport(a,links)/12
            a=a/torch.linalg.vector_norm(a,dim=-1,keepdim=True)
        return a
    def holonomy(self,A):
        p,q,s,t=self.plaquettes.T;return A[p]@A[q]@A[s].transpose(-1,-2)@A[t].transpose(-1,-2)
    def action(self,z,A):
        z=z.reshape(self.size,-1);d=z[self.x]-torch.einsum('eij,ej->ei',A,z[self.y]);degree=torch.bincount(self.edges.flatten(),minlength=self.size)
        return .5*((d*d).sum()+((6-degree)[:,None]*z.square()).sum())

def fit_connections(grid,M):
    """Full orthogonal Procrustes on each edge, no frozen fiber directions."""
    d=grid.device; E=len(grid.edges); r=4
    # Smooth noncommuting generators, independently unconstrained fits on every bond.
    gen=rand((3,r,r),13,d);gen=(gen-gen.transpose(-1,-2))*.05
    coords=torch.tensor(grid.sites,dtype=DT,device=d)[grid.x]
    modulation=1+.1*torch.sin(coords.sum(-1)/3.)
    truth=torch.matrix_exp(gen[grid.axis]*modulation[:,None,None])
    initial=truth@rotations(E,r,.5,14,d)
    def observations(n,seed):
        right=rand((E,n,r),seed,d);left=right@truth.transpose(-1,-2)+.001*rand((E,n,r),seed+1,d);return left,right
    tr,rv=observations(128,20);va,vb=observations(192,30)
    def act(A,l,r):return float(.5*(l-r@A.transpose(-1,-2)).square().sum()/l.shape[1])
    def hol(A):return float(norm(grid.holonomy(A)-eye(r,d))/math.sqrt(len(grid.plaquettes)))
    A=initial;target=polar(tr.transpose(-1,-2)@rv);history=[]
    for i in range(25):
        A=polar(.65*A+.35*target);history.append(dict(step=i+1,train_Q=act(A,tr,rv),holdout_Q=act(A,va,vb),holonomy=hol(A)))
    report=dict(train_Q_before=act(initial,tr,rv),train_Q_after=act(A,tr,rv),holdout_Q_before=act(initial,va,vb),holdout_Q_after=act(A,va,vb),holonomy_before=hol(initial),holonomy_after=hol(A),truth_holonomy=hol(truth),connection_truth_error_before=rel(initial,truth),connection_truth_error_after=rel(A,truth),orthogonality_error=float((A.transpose(-1,-2)@A-eye(r,d)).abs().max()),history=history,negative_determinant_edges=int((torch.linalg.det(A)<0).sum()),scope='unconstrained O(4) per edge; independent synthetic holdout')
    report['pass']=all(report[a]<report[b] for a,b in [('train_Q_after','train_Q_before'),('holdout_Q_after','holdout_Q_before'),('holonomy_after','holonomy_before'),('connection_truth_error_after','connection_truth_error_before')]) and report['orthogonality_error']<1e-12
    return A,truth,report

class Universe:
    def __init__(self,grid,A,M,section,gamma=.3,nu=.2,kappa=.3,spectrum=True):
        self.grid=grid;self.A=A;self.device=A.device;self.r=A.shape[-1];self.dim=grid.size*self.r;self.gamma=gamma;self.nu=nu;self.kappa=kappa
        self.M=M.expand(grid.size,-1,-1).clone() if M.ndim==2 else M.clone();self.section=section;self.links=grid.links(A)
        if not torch.isfinite(self.M).all() or float((self.M-self.M.transpose(-1,-2)).abs().max())>1e-12:raise ValueError('invalid Weil metric')
        ev,V=torch.linalg.eigh(self.M)
        if float(ev.min())<=0:raise ValueError('nonpositive Weil metric')
        self.m_min=float(ev.min());self.m_max=float(ev.max());self.S=(V*ev.sqrt().unsqueeze(-2))@V.transpose(-1,-2)
        self.lmax_bound=(12+gamma)*self.m_max
        self.smooth_steps=8; self.smooth_delta=.8/self.lmax_bound
        if float((section.square().sum(-1)-1).abs().max())>1e-12:raise ValueError('section not unit')
        if spectrum:self.spectral()
    def site_apply(self,z,m):return torch.einsum('sij,...sj->...si',m,z)
    def HA(self,z):
        z=z.reshape(*z.shape[:-1],self.grid.size,self.r);return (6*z-self.grid.transport(z,self.links)).flatten(-2)
    def L(self,z):
        a=z.reshape(*z.shape[:-1],self.grid.size,self.r);s=self.site_apply(a,self.S);h=self.HA(s.flatten(-2)).reshape_as(a)
        return (self.site_apply(h,self.S)+self.gamma*self.site_apply(a,self.M)).flatten(-2)
    def spectral(self):
        g=self.grid;d=self.dim;r=self.r;rows=torch.arange(g.size,device=self.device)[:,None]*r+torch.arange(r,device=self.device)[None,:]
        L=torch.zeros((d,d),device=self.device,dtype=DT);L[rows[:,:,None],rows[:,None,:]]=(6+self.gamma)*self.M
        b=-self.S[g.x]@self.A@self.S[g.y]
        L[rows[g.x,:,None],rows[g.y,None,:]]=b;L[rows[g.y,:,None],rows[g.x,None,:]]=b.transpose(-1,-2)
        self.lam,self.V=torch.linalg.eigh(L);del L
        if float(self.lam[0])<=0:raise ValueError('noncoercive operator')
        self.weights=self.lam.sqrt().clamp_min(1.);self.update_bounds()
        return self
    def update_bounds(self):
        self.filter=(1-self.smooth_delta*self.lam)**self.smooth_steps
        if float(self.filter.min())<=0:raise ValueError("noninvertible local averaging")
        rho=float(self.filter.max());self.beta2=math.sqrt(6)*self.kappa*rho**3;self.beta=math.sqrt(6)*self.kappa*float((self.filter*self.weights.sqrt()).max())*float((self.filter/self.weights.sqrt()).max())**2
        self.lam_lower=(sum(2-2*math.cos(math.pi/(q+1)) for q in self.grid.shape)+self.gamma)*self.m_min
    def modal_B(self,a,b,N,out=None):
        U=self.V[:,:N];out=self.dim if out is None else out
        za=(a*self.filter[:N])@U.T;zb=za if a is b else (b*self.filter[:N])@U.T
        return (self.edge_B(za,zb)@self.V[:,:out])*self.filter[:out]
    def smooth(self,a):
        for _ in range(self.smooth_steps):a=a-self.smooth_delta*self.L(a)
        return a
    def B(self,a,b,axis=None):
        a1=self.smooth(a);b1=a1 if a is b else self.smooth(b)
        return self.smooth(self.edge_B(a1,b1,axis))
    def edge_B(self,a,b,axis=None):
        aa=a.reshape(*a.shape[:-1],self.grid.size,self.r);bb=b.reshape_as(aa)
        c=(aa*self.section).sum(-1)
        weights=(c[..., :,None]+c[..., self.grid.ni])*self.grid.derivative_sign
        if axis is not None:weights=weights*(self.grid.axis[self.grid.ei]==axis)
        return (self.kappa*torch.einsum('skij,...skj,...sk->...si',self.links,bb[...,self.grid.ni,:],weights)).flatten(-2)
    def gauge_transform(self,z,G):
        return self.site_apply(z.reshape(*z.shape[:-1],self.grid.size,self.r),G).flatten(-2)
    def gauge(self,G,spectrum=False,transport_basis=False):
        x,y=self.grid.x,self.grid.y;out=Universe(self.grid,G[x]@self.A@G[y].transpose(-1,-2),G@self.M@G.transpose(-1,-2),(G@self.section.unsqueeze(-1)).squeeze(-1),self.gamma,self.nu,self.kappa,spectrum)
        out.smooth_steps=self.smooth_steps;out.smooth_delta=self.smooth_delta
        if spectrum:out.update_bounds()
        if transport_basis:
            # Exact gauge conjugation of the chosen spectral frame, including degeneracies.
            out.V=torch.empty_like(self.V)
            for i in range(0,self.dim,64):out.V[:,i:i+64]=self.gauge_transform(self.V[:,i:i+64].T.contiguous(),G).T
            out.lam=self.lam.clone();out.weights=self.weights.clone();out.update_bounds()
        return out
    def transfer(self,z,t):return ((z@self.V)*torch.exp(-t*self.nu*self.lam))@self.V.T
    def integrate(self,z0,N,T=16.,dt=.025):
        steps=round(T/dt);dt=T/steps;U=self.V[:,:N].contiguous();l=self.lam[:N];a=z0@U
        h=torch.exp(-.5*dt*self.nu*l);q=h*h
        def f(v):
            return -self.modal_B(v,v,N,N)
        out=[a]
        for _ in range(steps):
            k1=f(a);k2=f(h*(a+dt/2*k1));k3=f(h*a+dt/2*k2);k4=f(q*a+dt*h*k3)
            a=q*a+dt/6*(q*k1+2*h*(k2+k3)+k4);out.append(a)
        return torch.stack(out),dt
    def full_rk(self,z0,T,dt):
        steps=round(T/dt);dt=T/steps;z=z0.clone();out=[z]
        def f(a):return -self.nu*self.L(a)-self.B(a,a)
        for _ in range(steps):
            k1=f(z);k2=f(z+dt/2*k1);k3=f(z+dt/2*k2);k4=f(z+dt*k3);z=z+dt/6*(k1+2*k2+2*k3+k4);out.append(z)
        return torch.stack(out),dt


class GeneralCertificate:
    """General finite-dimensional M4 analogue. No symmetry restriction or tail override.
    Fixed, invertible local averaging J=(I-delta L)^8 is part of B, not P_N.
    All estimates use the full spectrum, including every omitted mode.
    """
    def __init__(self,u,leading=16):
        self.u=u;u.update_bounds();m=u.weights;self.leading=min(leading,u.dim)
        self.spatial=u.dim>256
        self.c=[]
        if not self.spatial:
            for j in range(self.leading):
                w=u.V[:,j]*u.filter[j];blocks=[]
                for i in range(0,u.dim,64):
                    v=u.V[:,i:i+64].T*u.filter[i:i+64,None];a=w.expand_as(v)
                    blocks.append((u.edge_B(a,v)+u.edge_B(v,a))@u.V*u.filter)
                J=torch.cat(blocks)*m.sqrt()[None,:]/m.sqrt()[:,None]
                H=J+J.T
                self.c.append(float(torch.linalg.eigvalsh(H).abs().max())/6)
                del J,H,blocks
        self.c=torch.tensor(self.c,device=u.device,dtype=DT)
        self.proof_ok=u.beta<=128*u.lam_lower
        self.alpha=float((u.filter/m.sqrt()).max())
        self.kfac=float((u.filter*(m-m.min())/m.sqrt()).max())*self.alpha
        self.dfac=float((u.filter*m.sqrt()).max())*self.alpha
    def spatial_jacobian(self,a,N):
        # a: arbitrary leading-modal coefficients. Bound the actual full-field
        # Jacobian by block row/column sums, including ALL 3 axes and all fibers.
        # Weighted skew cancellation subtracts m_min I from W for K(w).
        u=self.u;g=u.grid
        w=((a*u.filter[:N])@u.V[:,:N].T).reshape(*a.shape[:-1],g.size,4)
        c=(w*u.section).sum(-1)
        kr=((c[..., :,None]+c[...,g.ni]).abs()*.5*g.mask).sum(-1).amax(-1)
        nb=w[...,g.ni,:]
        diagonal=torch.einsum('skij,...skj,sk->...si',u.links,nb,g.derivative_sign).norm(dim=-1)
        wn=w.norm(dim=-1)
        row=diagonal+(.5*wn[...,g.ni]*g.mask).sum(-1)
        col=diagonal+.5*g.mask.sum(-1)*wn
        return kr,row.amax(-1),col.amax(-1)
    def cross(self,a,N):
        if self.spatial:
            kr,rb,cb=self.spatial_jacobian(a,N)
            return self.u.kappa*(self.kfac*kr+self.dfac*(rb*cb).sqrt())/3
        u=self.u;k=min(N,self.leading);m=u.weights
        return (a[...,:k].abs()*self.c[:k]).sum(-1)+(2*u.beta/3)*(a[...,k:].square()*m[k:N]).sum(-1).sqrt()
    def bound(self,a,dt,z0,N):
        u=self.u;m=u.weights;w=m[:N]*(1+m[:N]);l=u.lam[:N];k=min(N,self.leading);nu=u.nu
        # Exact Bernstein polynomial coefficients of the full quadratic residual.
        # Cubic is only a posteriori interpolant of computed autonomous samples, not forcing.
        rhs=-nu*l*a-u.modal_B(a,a,N,N)
        p=torch.stack((a[:-1],a[:-1]+dt*rhs[:-1]/3,a[1:]-dt*rhs[1:]/3,a[1:]),dim=1)
        def elevate(x,n):
            return torch.stack([sum(math.comb(n,i)*math.comb(6-n,j-i)/math.comb(6,j)*x[:,i] for i in range(max(0,j-(6-n)),min(n,j)+1)) for j in range(7)],dim=1)
        vals=[]
        for q in p.split(16):
            # Compute all sixteen bilinear pairs in one batched kernel; same coefficients.
            pairs=[(i,j) for i in range(4) for j in range(4)]
            left=torch.cat([q[:,i] for i,j in pairs]);right=torch.cat([q[:,j] for i,j in pairs])
            product=torch.cat([u.modal_B(aa,bb,N) for aa,bb in zip(left.split(64),right.split(64))]).reshape(4,4,len(q),u.dim)
            b=torch.stack([sum(math.comb(3,i)*math.comb(3,j-i)/math.comb(6,j)*product[i,j-i] for i in range(max(0,j-3),min(3,j)+1)) for j in range(7)],1)
            defect=(elevate(3*(q[:,1:]-q[:,:-1])/dt,2)+elevate(nu*l*q,3)+b[:,:,:N]).norm(dim=2).max(1).values
            f=(b[:,:,N:]*torch.sqrt(m[N:]/u.lam[N:])).norm(dim=2).max(1).values if N<u.dim else torch.zeros_like(defect)
            pn=q.norm(dim=2).max(1).values
            lor=(q.abs()*w).sum(2).max(1).values
            if self.spatial:
                kr,rb,cb=(x.max(1).values for x in self.spatial_jacobian(q,N))
                db=(rb*cb).sqrt();lc=u.kappa*(self.kfac*kr+self.dfac*db)/3
                lip=u.kappa*float(u.filter.max())**2*db
            else:
                lc=self.cross(q,N).max(1).values;lip=u.beta2*pn;kr=rb=cb=torch.zeros_like(pn)
            vals.append(torch.stack((defect,f,pn,lor,lc,lip,kr,rb,cb),1))
        vals=torch.cat(vals).cpu().tolist()
        e=float(norm(a[0]-z0@u.V[:,:N]));errmax=e;Lup=Fup=0.;dmax=0.
        # Unweighted projected interpolation error: B(p,e), B(e,e) skew-cancel.
        # The coefficient is valid for arbitrary fields, with no small-error assumption.
        fbeta=math.sqrt(6)*u.kappa*float(u.filter.max())**2*float((u.filter[N:]*torch.sqrt(m[N:]/u.lam[N:])).max()) if N<u.dim else 0.
        lerr=max(float(norm(w)),2*u.kappa*float(u.filter.max())*(self.kfac+self.dfac)) if self.spatial else max(float(norm(w)),float(norm(self.c[:k]))+(2*u.beta/3)*math.sqrt(float(m[:N].max())))
        for defect,f,pn,lor,lc,lip,kr,rb,cb in vals:
            K=lip-nu*float(l[0]);end=math.exp(K*dt)*e+defect*(math.expm1(K*dt)/K if abs(K)>1e-14 else dt)
            E=max(e,end);errmax=max(errmax,E);dmax=max(dmax,defect)
            if self.spatial:
                # Every row/column sum and K row norm increases by at most 6 rho ||e||.
                shift=6*float(u.filter.max())*E
                crossupper=u.kappa*(self.kfac*(kr+shift)+self.dfac*math.sqrt((rb+shift)*(cb+shift)))/3
                Lup+=dt*max(lor+float(norm(w))*E,crossupper)
            else:Lup+=dt*(max(lor,lc)+lerr*E)
            Fup+=dt*(f+fbeta*E*(2*pn+E))**2;e=end
        return dict(continuous_L_upper=Lup,continuous_F_upper=Fup,interpolant_defect_max=dmax,interpolant_error_upper=errmax,tail_bilinear_bound=fbeta,bound_scope='full projected Hermite/Bernstein defect and actual full-basis tail; exact-arithmetic inequalities evaluated FP64, not interval rounding')
    def diagnostic(self,a,dt,z0,N):
        u=self.u; l=u.lam[:N];m=u.weights;w=m[:N]*(1+m[:N]);k=min(N,self.leading);nu=u.nu
        b=torch.cat([u.modal_B(q,q,N) for q in a.split(32)])
        F=(b[:,N:].square()*(m[N:]/u.lam[N:])).sum(1);Y=(a.square()*m[:N]).sum(1);D=(a.square()*m[:N]*l).sum(1)
        Lor=(a.abs()*w).sum(1);Lc=self.cross(a,N);L=torch.maximum(Lor,Lc)
        diff=-nu*a*l-b[:,:N];diss=(a.square()*l).sum(1);energy=.5*a.square().sum(1)
        def integ(v):return float(dt/3*(v[0]+v[-1]+4*v[1:-1:2].sum()+2*v[2:-1:2].sum()))
        y0=float(((z0@u.V[:,N:]).square()*m[N:]).sum());fi=integ(F);li=integ(L);th=(nu/512)**2
        def cval(f,l):return math.exp(6*l)*(y0+2/nu*f) if 6*l<700 else float('inf')
        c=cval(fi,li);up=self.bound(a,dt,z0,N);cu=cval(up['continuous_F_upper'],up['continuous_L_upper']);lin=a[0]*torch.exp(-torch.arange(len(a),dtype=DT,device=u.device)[:,None]*dt*nu*l)
        nld=(a-lin).norm(dim=1);report=dict(N=N,Y_initial_tail=y0,Y_integral=integ(Y),D_integral=integ(D),F_integral=fi,L_integral=li,L_original_integral=integ(Lor),L_cross_integral=integ(Lc),C_N=c,C_N_continuous_upper=cu,threshold=th,residual_fraction=(2/nu*fi)/(y0+2/nu*fi),bilinear_beta=u.beta,beta_limit=128*u.lam_lower,lambda_analytic_lower=u.lam_lower,bootstrap_conditions=self.proof_ok,pointwise_energy_identity_relative=float(((a*diff).sum(1)+nu*diss).abs().max()/(nu*diss).abs().max()),integrated_energy_balance_relative=abs(float(energy[-1]-energy[0])+nu*integ(diss))/float(energy[0]),skew_inner_product_max=float((a*b[:,:N]).sum(1).abs().max()),energy_monotone=bool((energy[1:]<=energy[:-1]+1e-15).all()),max_nonlinear_vs_linear_relative=float((nld/a.norm(dim=1)).max()),max_nonlinear_vs_linear_relative_to_initial=float(nld.max()/norm(z0)),**up)
        report['certificate_pass']=self.proof_ok and c<th and cu<th and fi>1e-18
        return report

class UniverseBridge:
    """Spectral isometry and autonomous initial-value evolution only."""
    def __init__(self,u):self.u=u
    def embed(self,h):
        if not 0<h.shape[-1]<=self.u.dim:raise ValueError('invalid width')
        return h@self.u.V[:,:h.shape[-1]].T
    def read(self,z,width):return z@self.u.V[:,:width]
    def evolve(self,initial,T,dt):
        a,h=self.u.integrate(initial,self.u.dim,T,dt)
        return a@self.u.V.T,h
    def save(self,path,initial,fields,widths,T,dt):
        u=self.u
        data=dict(A=u.A,M=u.M,section=u.section,eigenvalues=u.lam,eigenvectors=u.V,initial=initial,fields=fields,widths=torch.tensor(widths,dtype=torch.int64),shape=torch.tensor(u.grid.shape,dtype=torch.int64),parameters=torch.tensor([u.gamma,u.nu,u.kappa,u.smooth_steps,u.smooth_delta,T,dt],dtype=DT))
        save_file({k:v.detach().cpu().contiguous() for k,v in data.items()},str(path))
    @classmethod
    def load(cls,path,device):
        d=load_file(str(path),device='cpu');d={k:v.to(device) for k,v in d.items()};gamma,nu,kappa,steps,delta,T,dt=d['parameters'].tolist();g=Lattice(tuple(d['shape'].tolist()),device);u=Universe(g,d['A'],d['M'],d['section'],gamma,nu,kappa,False);u.smooth_steps=int(steps);u.smooth_delta=delta;u.lam=d['eigenvalues'];u.V=d['eigenvectors'];u.weights=u.lam.sqrt().clamp_min(1.);u.update_bounds();return cls(u),d
