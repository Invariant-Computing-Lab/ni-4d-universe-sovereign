import time,json,copy,sys
from sovereign_local import *
from sovereign_gpu import safe,source_hashes
from publication_models import section_b_publication

def fixture():
 torch.set_num_threads(4);torch.manual_seed(711);sealed,_=load_sealed(ROOT/'LOCAL_CORE_FIXTURE.safetensors','cpu',local_fixture=True)
 d=128;W=[rand((d,d),100+i,'cpu')/math.sqrt(d)*.025 for i in range(12)]
 def trajectory(seed,n):
  x=rand((n,d),seed,'cpu')*.1;out=[x]
  for w in W:x=x+torch.tanh(x@w);out.append(x)
  return out
 train=trajectory(711,8192);val=trajectory(712,2048);test=trajectory(713,4096)
 f,g,aud,A=geometry(sealed,train[:9],val[:9],16);return sealed,f,g,aud,A,train,val,test

def save(name,d): (ROOT/name).write_text(json.dumps(safe(d),indent=2,allow_nan=False))
if __name__=='__main__':
 pre=locks();start=time.monotonic();sealed,f,g,aud,A,train,val,test=fixture();hold=geometry_holdout(sealed,A,test[:9]);ood=geometry_holdout(sealed,A,test[8:13]);mode=sys.argv[1]
 if mode=='A':
  a=section_a(sealed,f,aud,A,test);print('normal A', {k:v['pass_'] for k,v in a.items()},flush=True)
  save('LOCAL_A_INTERIM.json',dict(section_A=a,geometry_validation=g,geometry_test=hold,geometry_ood=ood,sha256_before=pre,sha256_after=locks()))
  z=test[0]@f['canonical']['chart'];gen=torch.Generator().manual_seed(20261217);den=torch.randn((len(z),3),generator=gen,dtype=D).square().mean(1).sqrt();z=z/den[:,None];z[0]=z[0]*(10/z[0].norm());B=f['canonical']['B'];B=B*(56.5/B.norm());a0,a3=a0_a3(B,f['canonical']['lam'],f['canonical']['nu'],z,aud['canonical'],True);print('stress A',a0['pass_'],a3['pass_'],flush=True);save('LOCAL_STIFF_A_INTERIM.json',dict(A0=a0,A3=a3,B_norm=float(B.norm()),first16_norms=z[:16].norm(dim=-1).tolist()))
 elif mode in ('B','stiff'):
  if mode=='stiff':
   f0=f;f=copy.deepcopy(f)
   for fr in f.values():fr['B']*=56.5/fr['B'].norm()
   def stressed(states,seed):
    gen=torch.Generator().manual_seed(seed);den=torch.randn((len(states[0]),3),generator=gen,dtype=D).square().mean(1).sqrt();mult=1/den;mult[0]=10/(states[0][0]@f0['canonical']['chart']).norm();return [x*mult[:,None] for x in states]
   train,val,test=(stressed(s,seed) for s,seed in zip((train,val,test),(20261215,20261216,20261217)))
  partial={};prefix='LOCAL_B' if mode=='B' else 'LOCAL_STIFF_B'
  def checkpoint(name,r):partial[name]=r;save(prefix+'_PARTIAL.json',partial)
  b=section_b_publication(sealed,f,train,val,test,on_model=checkpoint);save(prefix+'_INTERIM.json',b)
 else:raise ValueError(mode)
 print('elapsed',time.monotonic()-start,flush=True)
