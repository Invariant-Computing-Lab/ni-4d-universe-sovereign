"""Exact finite M2 open formula. CPU mpmath is required for 45/55 dps;
all binary floating-point spectral tests and weighted solves are CUDA FP64.
"""
import mpmath as mp
import torch
from original import Natura_M2_Weil_45dps_Reconstruction as source

def gram_mp(n,dps,spacing=".25"):
    with mp.workdps(dps):
        s,w,o=map(mp.mpf,(spacing,'.55','85.7'))
        limit=int(mp.floor(mp.exp((n-1)*s+4*w)))
        powers=[(mp.log(j),a/mp.sqrt(j)) for j,a in source.coeffs('ZETA',limit)]
        v=[]
        for k in range(n):
            d=k*s;R=abs(d)+4*w
            h=lambda u:w*mp.exp(mp.j*o*u)*source.b7((u-d)/w)
            v.append(source.moment(-mp.mpf('.5'),w,o,d)+source.moment(mp.mpf('.5'),w,o,d)-mp.fsum(a*(h(u)+h(-u)) for u,a in powers if u<R)+source.gamma_integral(d,w,o,1,0))
        m=mp.matrix([[v[i-j] if i>=j else mp.conj(v[j-i]) for j in range(n)] for i in range(n)])
        ev=mp.eighe(m,eigvals_only=True)
        if ev[0]<=0:raise ValueError('M2 nonpositive finite Gram')
        return m,ev[0],len(powers)

def checked_gram(device,n=4,spacing="1.0"):
    a,e,count=gram_mp(n,45,spacing); b,f,_=gram_mp(n,55,spacing)
    with mp.workdps(65):
        diff=mp.sqrt(mp.fsum(abs(a[i,j]-b[i,j])**2 for i in range(n) for j in range(n))/mp.fsum(abs(b[i,j])**2 for i in range(n) for j in range(n)))
        ed=abs(e-f)/abs(f)
        if diff>mp.mpf('1e-10') or ed>mp.mpf('1e-8'): raise ValueError('M2 convergence failed')
        m=torch.tensor([[float(mp.re(b[i,j])) for j in range(n)] for i in range(n)],device=device,dtype=torch.float64)
        emin=str(f); ds=str(diff); es=str(ed)
    # Trace normalization changes units only, not the sign or condition number.
    scale=float(m.trace()/n); m=m/scale
    ev=torch.linalg.eigvalsh(m); c=torch.linalg.cholesky(m)
    if ev[0]<=0: raise ValueError('M2 nonpositive')
    return m,dict(n=n,spacing=spacing,width='.55',omega='85.7',prime_power_count=count,dps=[45,55],min_eigenvalue_mp=emin,relative_45_55_difference=ds,relative_eigenvalue_difference=es,trace_normalization=scale,min_eigenvalue=float(ev[0]),max_eigenvalue=float(ev[-1]),condition=float(ev[-1]/ev[0]),cholesky_relative_error=float(torch.linalg.norm(c@c.T-m)/torch.linalg.norm(m)),positive=True,no_loading_or_clipping=True)
