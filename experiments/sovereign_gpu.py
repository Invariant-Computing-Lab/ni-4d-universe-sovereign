"""Real-data production evaluation, only 64-mode operators are trained.
No OLMoE optimizer, MoE replacement, retraction, or synthetic production states.
"""
import gc,hashlib,json,math,os,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from step2_v31_audit import load_sealed,digest,metrics,SEALED_SHA,SEALED_BYTES
from step2_v2_core import geometry,geometry_holdout
from universe_4d_pure_core import Universe,eye,rand,rotations
from sovereign_local import LOCKS,section_a,Sovereign,MatchedMLP,MatchedQuadratic,rk4,rel,modal_states,accuracy,long_rollout
ROOT=Path(__file__).resolve().parent
SCOPE=('Numerical tests on a finite 8192-dimensional lattice and its 64-mode projections, and on real OLMoE modal trajectories. '
       'A2 provides a coercivity counterexample, A3 finite-step RK4 divergence, not proof of a continuous singularity or universal structural necessity. '
       'Gauge OOD contrasts transported with deliberately frozen projection; it does not exclude equivariant Euclidean architectures. '
       'No continuous infinite-dimensional Millennium proof or full 16-layer LLM PPL equivalence is claimed.')
def source_hashes():
    out={k:digest(ROOT/k) for k in LOCKS if k!='LOCAL_CORE_FIXTURE.safetensors'}
    if out!={k:v for k,v in LOCKS.items() if k!='LOCAL_CORE_FIXTURE.safetensors'}:raise ValueError('sealed source hash mismatch')
    return out

def atomic_json(p,x):
    p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)

def safe(x):
    if isinstance(x,float) and not math.isfinite(x):return 'INF' if x>0 else '-INF' if x<0 else 'NaN'
    if isinstance(x,dict):return {k:safe(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [safe(v) for v in x]
    return x

@torch.no_grad()
def capture_real(cache,device='cuda'):
    # Reuse exact pinned HF cached snapshot. Do not download missing data.
    from huggingface_hub import snapshot_download
    from datasets import load_dataset,DownloadConfig
    from transformers import AutoModelForCausalLM,AutoTokenizer
    lock=json.loads((ROOT/'SOURCE_LOCKS.json').read_text())
    snap=Path(snapshot_download(lock['model'],revision=lock['revision'],cache_dir=str(cache/'hub'),local_files_only=True))
    if snap.name!=lock['revision']:raise ValueError('cached snapshot revision mismatch')
    # Cache blob IDs are content-addressed upstream SHA256; verify IDs, lengths,
    # and pinned names, not a second 27.7GB full byte read (budget). The sealed
    # core and locked sources are fully rehashed separately, twice.
    shards={}
    for name,entry in lock['safetensors'].items():
        f=snap/name
        if f.stat().st_size!=entry['bytes'] or f.resolve().name!=entry['sha256']:raise ValueError('cached shard identity mismatch: '+name)
        shards[name]=dict(bytes=f.stat().st_size,expected_sha256=entry['sha256'],cached_blob_id=f.resolve().name,full_byte_rehash=False)
    if set(p.name for p in snap.glob('*.safetensors'))!=set(shards):raise ValueError('unexpected shard set')
    tok=AutoTokenizer.from_pretrained(str(snap),local_files_only=True)
    tokens={};splits={}
    for split,entry in lock['splits'].items():
        ds=load_dataset(lock['dataset'],'wikitext-2-raw-v1',split=split,revision=lock['dataset_revision'],cache_dir=str(cache/'datasets'),download_config=DownloadConfig(local_files_only=True))
        ids=[]
        for text in ds['text']:
            if text.strip():ids.extend(tok.encode(text,add_special_tokens=False)+[tok.eos_token_id])
            if len(ids)>=entry['tokens']:break
        t=torch.tensor(ids[:entry['tokens']],dtype=torch.long);sha=hashlib.sha256(t.numpy().tobytes()).hexdigest()
        if len(t)!=entry['tokens'] or sha!=entry['sha256']:raise ValueError('token SHA mismatch: '+split)
        tokens[split]=t;splits[split]=dict(tokens=len(t),sha256=sha)
    model=AutoModelForCausalLM.from_pretrained(str(snap),torch_dtype=torch.bfloat16,device_map={'':device},local_files_only=True,attn_implementation='sdpa',use_safetensors=True).eval();model.requires_grad_(False)
    c=model.config
    if (c.hidden_size,c.intermediate_size,c.num_hidden_layers,c.num_experts,c.num_experts_per_tok)!=(2048,1024,16,64,8):raise ValueError('model architecture mismatch')
    class CaptureDone(Exception):pass
    H=None
    def hook(j):
        def f(mod,args,kwargs):
            h=args[0] if args else kwargs['hidden_states'];H[j].append(h[:,1:,:].reshape(-1,2048).detach().clone())
            if j==12:raise CaptureDone()
        return f
    handles=[model.model.layers[l].register_forward_pre_hook(hook(j),with_kwargs=True) for j,l in enumerate(range(2,15))]
    states={}
    try:
        for split,t in tokens.items():
            H=[[] for _ in range(13)];windows=[]
            for j in range(0,len(t),128):
                prefix=t[j-1:j] if j else torch.tensor([tok.eos_token_id],dtype=torch.long);windows.append(torch.cat([prefix,t[j:j+128]]))
            for batch in torch.stack(windows).split(8):
                try:model.model(input_ids=batch.to(device),use_cache=False,return_dict=True)
                except CaptureDone:pass
                else:raise RuntimeError('capture did not reach layer 14')
            states[split]=[torch.cat(h).double() for h in H]
            if any(x.shape!=(len(t),2048) or not bool(torch.isfinite(x).all()) for x in states[split]):raise ValueError('capture shape or finiteness')
    finally:
        for h in handles:h.remove()
        del model;gc.collect();torch.cuda.empty_cache() if str(device).startswith('cuda') else None
    return states,dict(model=lock['model'],revision=lock['revision'],dataset=lock['dataset'],dataset_revision=lock['dataset_revision'],splits=splits,safetensors=shards,zero_synthetic_production_inputs=True,context_tokens=128,prefix_policy='one preceding token or EOS',captured_hidden_layers=list(range(2,15)),capture_dtype='BF16 actual native OLMoE; promoted to FP64',full_model_training_steps=0,early_exit='pre-hook of decoder layer 14; exact H[2..14], no logits needed')

@torch.no_grad()
def lanczos_min(u,steps=160):
    # Full reorthogonalized Krylov projection of the actual sealed L matvec.
    # Ritz minimum is an upper bound; below the claimed lower bound is a valid
    # Rayleigh witness even before convergence. Report residual, not fake exact eig.
    d=u.dim;dev=u.device;k=min(steps,d);Q=torch.empty((k,d),device=dev,dtype=torch.float64);q=rand((d,),918,dev);q=q/q.norm();alphas=[];betas=[];last=q.new_zeros(());prev=torch.zeros_like(q)
    for j in range(k):
        Q[j]=q;z=u.L(q[None])[0]-last*prev;alpha=q@z;z=z-alpha*q
        for _ in range(2):z=z-(Q[:j+1]@z)@Q[:j+1]
        beta=z.norm();alphas.append(alpha)
        if float(beta)<1e-13 or j==k-1:break
        betas.append(beta);prev=q;q=z/beta;last=beta
    T=torch.diag(torch.stack(alphas))
    if betas:
        b=torch.stack(betas);T=T+torch.diag(b,1)+torch.diag(b,-1)
    ev,V=torch.linalg.eigh(T);v=V[:,0]@Q[:len(alphas)];v=v/v.norm();Lv=u.L(v[None])[0];rq=float(v@Lv);res=float((Lv-rq*v).norm());return rq,res,len(alphas)

@torch.no_grad()
def a2_production(sealed,A):
    g=sealed.grid;I=eye(4,A.device);R=rand(A.shape,712,A.device);R=R/R.norm(dim=(-1,-2),keepdim=True);out={}
    for name,links in [('canonical',A),('flat',I.expand_as(A)),('eps_0.05',A+.05*R),('eps_0.25',A+.25*R),('scale_1.25',1.25*A)]:
        u=Universe(g,links,sealed.M,sealed.section,sealed.gamma,sealed.nu,sealed.kappa,False)
        # Exact Frobenius self-adjoint error from all nonzero 4x4 blocks,
        # evaluated independently in both directions (no dense 8192^2 matrix).
        diag=(6+u.gamma)*u.M;f=-u.S[g.x]@links@u.S[g.y];b=-u.S[g.y]@links.transpose(-1,-2)@u.S[g.x]
        err=float(((diag-diag.transpose(-1,-2)).square().sum()+2*(f-b.transpose(-1,-2)).square().sum()).sqrt()/(diag.square().sum()+f.square().sum()+b.square().sum()).sqrt())
        lo,res,k=lanczos_min(u);bound=(sum(2-2*math.cos(math.pi/(q+1)) for q in g.shape)+sealed.gamma)*u.m_min
        out[name]=dict(round_trip_max_error=float((links@links.transpose(-1,-2)-I).abs().max()),relative_self_adjoint_error=err,L_min=lo,L_min_kind='Rayleigh-Ritz upper estimate (verified actual L matvec)',ritz_residual=res,lanczos_steps=k,lam_lower=bound,lower_bound_broken=lo<bound,non_self_adjoint=err>=1e-12)
    out['pass_']=all(out[k]['round_trip_max_error']>0.05 for k in ('eps_0.05','eps_0.25','scale_1.25')) and out['scale_1.25']['lower_bound_broken'];out['identity']='Reverse links are A^T; self-adjointness does not require orthogonality.';return out

@torch.no_grad()
def gauge_error(sealed,frame,m,scale,test,transport):
    G=rotations(sealed.grid.size,4,.7,2026,sealed.device);G[::3,:,0]*=-1;E=sealed.V[:,:test.shape[-1]];phi=frame['phi'];phig=sealed.gauge_transform(phi.T,G).T if transport else phi
    num=den=0.
    for x in test.split(256):
        phys=x@E.T;physg=sealed.gauge_transform(phys,G)
        y=(m((phys@phi/scale).to(next(m.parameters()).dtype)).double()*scale)@phi.T;expected=sealed.gauge_transform(y,G)
        yg=(m((physg@phig/scale).to(next(m.parameters()).dtype)).double()*scale)@phig.T
        num+=float((yg-expected).square().sum());den+=float(expected.square().sum())
    return math.sqrt(num/max(den,1e-300))

def experiment(state,cache,report,checkpoint,run_dir=None):
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.manual_seed(711)
    report['source_sha256_before']=source_hashes();sealed,meta=load_sealed(state,'cuda');report['sealed_state']=meta;report['epistemic_scope']=SCOPE;report['full_model_training_steps']=0
    from weil_metric import checked_gram
    M,m2=checked_gram('cuda');m2['sealed_metric_error']=float((sealed.M-M).abs().max());assert m2['sealed_metric_error']<1e-12;report['M2']=m2
    report['protocol']=dict(A_rollout_initial_states=16,A3_aligned_initial_states=1,A3_random_initial_states=16,A_steps=2000,A_dt=[.005,.05],A3_dt=.05,A3_rk4_dt_policy="0.05 if B.norm<=10 else 0.005",A3_fine_dt=.005,B_optimizer_steps_per_model=500,B_training_batch_trajectories=128,B_rollout_initial_states=4096,B_rollout_steps=1000,B_model_count=8,B_train_layers=list(range(2,11)),B_ood_layers=list(range(10,15)),no_retraction_or_clipping=True);checkpoint('sealed_verified')
    data,source=capture_real(cache);report['sources']=source;checkpoint('olmoe_captured')
    train,val,test=(data[k] for k in ('train','validation','test'));frames,g,aud,A=geometry(sealed,train[:9],val[:9],64);hold=geometry_holdout(sealed,A,test[:9]);ood_hold=geometry_holdout(sealed,A,test[8:13]);report.update(geometry_validation=g,geometry_test=hold,geometry_ood=ood_hold,physics=aud,N_flow=64);checkpoint('geometry_compiled')
    a=section_a(sealed,frames,aud,A,test,a2_fn=a2_production);report['section_A']=a;checkpoint('part_A_done')
    from publication_models import section_b_publication,save_checkpoint
    report['section_B_partial']={}
    def on_model(name,data):
        report['section_B_partial'][name]=data;checkpoint('model_done_'+name)
    report['best_checkpoint_artifacts']={}
    def on_checkpoint(name,model,frame,metadata):
        artifact=save_checkpoint(run_dir/(name+'.safetensors'),model,frame,metadata)
        report['best_checkpoint_artifacts'][name]=artifact;checkpoint('trained_'+name);return artifact
    b=section_b_publication(sealed,frames,train,val,test,on_model=on_model,on_checkpoint=on_checkpoint if run_dir else None);report['section_B']=b;report.pop('section_B_partial');checkpoint('part_B_done')
    report['gates']={'locked_sources':source_hashes()==report['source_sha256_before'],'real_model_and_tokens':source['zero_synthetic_production_inputs'] and not meta['local_fixture'],'A0':a['A0']['pass_'],'A1':a['A1']['pass_'],'A2':a['A2']['pass_'],'A3':a['A3']['pass_'],'geometry':g['holdout_Q_compiled']<g['holdout_Q_identity'] and hold['holdout_Q_compiled']<hold['holdout_Q_identity'] and ood_hold['holdout_Q_compiled']<ood_hold['holdout_Q_identity'] and g['orthogonality_error']<1e-12 and g['holonomy_rms']>1e-6,'matched_dof':b['matched_dof'],'sovereign_stable':b['sovereign_stable'],'gauge_ood':b['gauge_pass']}
    report['scientific_pass']=all(report['gates'].values()) and b['training_protocol_pass'];report['recovery']=False
    return report
