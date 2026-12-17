"""Independent 45+ dps finite Weil B3/B7 Gram evaluator.
Implements the explicit formula and finite basis definitions in Natura-M2-ACT
(not the absent historical original file). Source gamma convention is preserved.
Mollification / universal Weil positivity is NOT established.
"""
from __future__ import annotations
import math
import mpmath as mp

BASES=[('n2_small',[-.3,.3],'.55','0'),
       ('n3_middle',[-.65,0,.65],'.72','0'),
       ('n4_broad',[-.9,-.3,.3,.9],'.82','0'),
       ('n3_freq_85p7',[-1,0,1],'1.25','85.7')]

def b7(x):
    x=mp.mpf(x)
    if abs(x)>=4:return mp.mpf('0')
    t=x+4
    return mp.fsum(((-1)**k)*math.comb(8,k)*(max(t-k,0)**7) for k in range(9))/5040

def primes(N):
    a=[True]*(N+1);a[:2]=[False,False]
    for p in range(2,int(N**.5)+1):
        if a[p]:
            for j in range(p*p,N+1,p):a[j]=False
    return [i for i,v in enumerate(a) if v]

def coeffs(mode,limit):
    if mode=='DH':
        kappa=(mp.sqrt(10-2*mp.sqrt(5))-2)/(mp.sqrt(5)-1)
        periodic=[0,1,kappa,-kappa,-1]
        a=lambda n: periodic[n%5]
        # Dirichlet log-derivative -f'/f = sum_{n>=2} b(n)/n^s
        b=[mp.mpf('0')]*(limit+1)
        for n in range(2,limit+1):
            b[n]=a(n)*mp.log(n)-mp.fsum(a(d)*b[n//d] for d in range(2,n+1) if n%d==0)
        return [(n,b[n]) for n in range(2,limit+1) if b[n]!=0]
    out=[];eta=mp.mpf('.18')
    for p in primes(limit):
        k=1
        while p**k<=limit:
            val=mp.log(p)
            if mode=='Z_MINUS' and p==2:
                val*=1+(-1)**(k+1)*(2**((mp.mpf('.5')+eta)*k)+2**((mp.mpf('.5')-eta)*k))
            out.append((p**k,val));k+=1
    return out

def moment(s,w,omega,delta):
    z=mp.mpc(s,omega)
    zhalf=z*w/2
    sinc=1 if abs(zhalf)<mp.mpf('1e-30') else mp.sinh(zhalf)/zhalf
    return w*w*mp.exp(z*delta)*sinc**8

def gamma_integral(delta,w,omega,q,a):
    # support h(v) <= R; gamma tail exact, not truncated
    R=4*w+abs(delta)
    h=lambda v: w*mp.exp(mp.j*omega*v)*b7((v-delta)/w)
    h0=h(0)
    def integrand(v):
        if abs(v)<mp.mpf('1e-35'):
            return (2*a-3)*h0/2
        num=2*mp.exp(-2*v)*h0 - mp.exp(-(a+mp.mpf('.5'))*v)*(h(v)+h(-v))
        return num/(-mp.expm1(-2*v))
    # breaks at spline knots, and on high-frequency oscillatory periods
    bp={mp.mpf('0'),R}
    for t in range(-4,5):
        for sgn in (-1,1):
            knot=sgn*(delta+t*w)
            if 0<knot<R:bp.add(knot)
    if abs(omega)>5:
        count=int(mp.ceil(R*abs(omega)/mp.mpf('2.5')))
        for i in range(1,count):bp.add(R*i/count)
    intervals=sorted(bp)
    I=mp.fsum(mp.quad(integrand,[l,r],method='gauss-legendre',maxdegree=8)
              for l,r in zip(intervals,intervals[1:]))
    tail=-h0*mp.log(1-mp.exp(-2*R))
    return (mp.log(mp.mpf(q)/mp.pi)-mp.euler)*h0 + I + tail

def compute(case,centers,wstr,ostr,precision=45):
    mp.mp.dps=precision
    cs=[mp.mpf(str(v)) for v in centers]
    w=mp.mpf(wstr);omega=mp.mpf(ostr)
    n=len(cs);R=4*w+max(cs)-min(cs)
    limit=int(mp.floor(mp.exp(R)))
    outputs={}
    lookup={mode:coeffs(mode,limit) for mode in ('ZETA','Z_MINUS','DH')}
    # cache by exact delta (uniform symmetric geometry)
    cache={}
    for mode in ('ZETA','Z_MINUS','DH'):
        q,a,poles={'ZETA':(1,0,True),'Z_MINUS':(4,0,True),'DH':(5,1,False)}[mode]
        mat=mp.matrix(n)
        for i in range(n):
            for j in range(i,n):
                delta=cs[i]-cs[j]
                key=(str(delta),str(q),str(a))
                if key not in cache:
                    cache[key]=gamma_integral(delta,w,omega,q,a)
                arch=cache[key]
                pole=moment(-mp.mpf('.5'),w,omega,delta)+moment(mp.mpf('.5'),w,omega,delta) if poles else 0
                arithmetic=mp.mpc(0)
                for k,b in lookup[mode]:
                    v=mp.log(k)
                    if v>R:continue
                    arithmetic+=b/mp.sqrt(k)*(w*mp.exp(mp.j*omega*v)*b7((v-delta)/w)+
                                              w*mp.exp(-mp.j*omega*v)*b7((-v-delta)/w))
                mat[i,j]=pole-arithmetic+arch
                if i!=j:mat[j,i]=mp.conj(mat[i,j])
        # gamma depends on indices; hermitian check pre eig
        herm=max(abs(mat[i,j]-mp.conj(mat[j,i])) for i in range(n) for j in range(n))
        imagdiag=max(abs(mp.im(mat[i,i])) for i in range(n))
        assert herm<mp.mpf('1e-30') and imagdiag<mp.mpf('1e-25'),(case,mode,herm,imagdiag)
        eig,_=mp.eighe(mat)
        scale=sum(abs(mat[i,i]) for i in range(n))
        outputs[mode]={
            'lambda_min':mp.nstr(eig[0],35),
            'eigenvalues':[mp.nstr(x,24) for x in eig],
            'matrix':[[mp.nstr(mat[i,j],24) for j in range(n)] for i in range(n)],
            'trace_abs':mp.nstr(scale,22),
            'smallest_eig_over_trace':mp.nstr(eig[0]/scale,22) if scale else None,
            'prime_or_integer_coefficient_count':len(lookup[mode]),
            'hermitian_error':mp.nstr(herm,5),
            'basis_support_R':mp.nstr(R,10),
            'limits':'FINITE_BASIS_ONLY; NOT RH OR ZETA_IDENTIFICATION'}
    return {'basis':case,'N':n,'w':wstr,'omega':ostr,'centers':[str(c) for c in cs],
            'decimal_digits':precision,'models':outputs}

def run():
    rows=[]
    for name,cs,w,om in BASES:
        print('M2 computing',name,flush=True)
        rows.append(compute(name,cs,w,om))
    return {'precision':'45 dps mpmath, B7 exact basis, full explicit pole/prime/Gamma finite matrix',
            'cases':rows,
            'mollification':'NOT_CERTIFIED',
            'global_Weil_positivity':'NOT_PROVEN',
            '45_digit_historical_original_replay':'NOT_AVAILABLE; NEW_INDEPENDENT_RECONSTRUCTION'}
if __name__=='__main__':
 import json
 print(json.dumps(run(),indent=2))
