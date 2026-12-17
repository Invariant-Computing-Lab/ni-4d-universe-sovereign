"""V3 acceptance: general 3D O(4), genuine tail, autonomous bridge. No model data."""
import argparse,hashlib,json,math,time
from pathlib import Path
import torch
from universe_4d_pure_core import *
from weil_metric import checked_gram
BUILD='NI-4D-PURE-CORE-V3.1';RECEIPT='NI_4D_PURE_CORE_V3_1_RECEIPT.json'
def atomic_json(path,obj):
    p=Path(path);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def file_sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def math_source_hashes():
    root=Path(__file__).resolve().parent
    return {n:file_sha(root/n) for n in ('universe_4d_pure_core.py','test_pure_core.py','weil_metric.py','original/Natura_M2_Weil_45dps_Reconstruction.py')}
def maximum_relative(a,b):return float(((a-b).norm(dim=-1)/b.norm(dim=-1).clamp_min(1e-300)).max())
def activity(u,z):
    B=u.B(z,z);eig=torch.linalg.eigh(u.M)[1];a=z.reshape(u.grid.size,4);b=B.reshape_as(a)
    f=lambda x: (u.site_apply(x,eig.transpose(-1,-2)).square().sum(0)/x.square().sum()).tolist()
    ax=[float(norm(u.B(z,z,axis=i))/norm(B)) for i in range(3)]
    spatial=[]
    for i in range(3):
        e=u.grid.axis==i;spatial.append(float(norm(a[u.grid.x[e]]-torch.einsum('eij,ej->ei',u.A[e],a[u.grid.y[e]]))/norm(a)))
    sv=torch.linalg.svdvals(a);r=dict(initial_metric_fiber_energy_fractions=f(a),nonlinear_metric_fiber_energy_fractions=f(b),axis_nonlinear_relative=ax,axis_covariant_variation=spatial,site_fiber_rank=int((sv>sv[0]*1e-8).sum()))
    r['pass']=min(r['initial_metric_fiber_energy_fractions'])>1e-5 and min(r['nonlinear_metric_fiber_energy_fractions'])>1e-5 and min(ax)>.01 and min(spatial)>.01 and r['site_fiber_rank']==4
    return r

def connection_checks(u):
    g=u.grid;S=u.S;d=S[g.x]@u.A-u.A@S[g.y];ev,V=torch.linalg.eigh(u.M)
    dm=V[g.x].transpose(-1,-2)@d@V[g.y];ener=dm.square().sum((0,1));sing=torch.linalg.eigvalsh(torch.einsum('eij,eik->jk',d,d));H=g.holonomy(u.A);by={};pairs=[]
    for i,x in enumerate(g.x[g.plaquettes[:,0]].tolist()):
        if x in by:pairs.append((by[x],i))
        else:by[x]=i
    pair=torch.tensor(pairs,device=u.device);a,b=H[pair[:,0]],H[pair[:,1]];nonab=float(norm(a@b-b@a)/norm(a@b));lower=(g.lambda_B+u.gamma)*u.m_min
    scalar_gap=sum(2-2*math.cos(math.pi/(q+1)) for q in g.shape);stronger=(scalar_gap+u.gamma)*u.m_min
    r=dict(noncommutator_relative=float(norm(d)/norm(S[g.x]@u.A)),noncommutator_metric_column_energy=ener.tolist(),noncommutator_min_gram_eigenvalue=float(sing[0]),nonabelian_plaquette_commutator_relative=nonab,lambda_B=g.lambda_B,HA_lower_bound=scalar_gap,L_lower_bound=lower,L_stronger_bound=stronger,L_min=float(u.lam[0]) if hasattr(u,'lam') else None)
    r['pass']=min(ener.tolist())>1e-6 and float(sing[0])>1e-8 and nonab>1e-5 and (r['L_min'] is None or r['L_min']>=stronger-1e-10);return r

def setup_universe(M,shape,device,spectral_cache=None):
    g=Lattice(shape,device);A,truth,fit=fit_connections(g,M);rootv=rand((4,),32,device);production=g.size>64
    if production:
        # Gauge-covariant section seed biased toward the low metric eigenspace;
        # this does not restrict the freely fitted links or the field to that eigenspace.
        _,W=torch.linalg.eigh(M);rootv=W[:,0]*(W[:,0]@rootv)+.08*rootv
    s=g.smooth_section(A,rootv)
    gamma,nu=(3.,.035) if production else (.2,.3)
    u=Universe(g,A,M,s,gamma,nu,1.,spectral_cache is None)
    if spectral_cache is not None:
        # Optional local exploration cache, never used on Modal. Verify all eigenpairs.
        from safetensors.torch import load_file
        d=load_file(str(spectral_cache),device='cpu');u.V=d['V'].to(device);u.lam=d['lam'].to(device);u.weights=u.lam.sqrt().clamp_min(1.);u.update_bounds()
        if u.V.shape!=(u.dim,u.dim) or not bool((u.lam[1:]>=u.lam[:-1]).all()):raise ValueError('invalid spectrum cache')
        num=den=0.
        for i in range(0,u.dim,64):
            v=u.V[:,i:i+64].T;lv=u.lam[i:i+64,None]*v;num+=float((u.L(v)-lv).square().sum());den+=float(lv.square().sum())
        if math.sqrt(num/den)>1e-12 or float(norm(u.V.T@u.V-eye(u.dim,device))/math.sqrt(u.dim))>1e-12:raise ValueError('spectrum cache not matched to current operator')
    if production:
        u.kappa=.95*128*u.lam_lower/u.beta;Nlow=8;amp=.0066
        coords=torch.tensor(g.sites,device=device,dtype=DT);env=torch.exp(-((coords-torch.tensor([5.,8.,3.],device=device)).square()*torch.tensor([.18,.22,.3],device=device)).sum(1));target=(env[:,None]*s).flatten()
        v=u.V[:,:Nlow].T@target
    else:
        # Preserve V3 local dynamics exactly (old conservative coefficient).
        u.kappa=.95*128*float(u.lam[0])/(math.sqrt(6)*math.sqrt(float(u.weights.max()))*float(u.filter.max())**3);Nlow=2;amp=.033;v=rand((Nlow,),123,device)
    u.update_bounds();z0=amp*(u.V[:,:Nlow]@(v/norm(v)));return u,truth,fit,rootv,z0,Nlow

def adaptive_certificate(u,z0,Nlow,T=16.,dt=.05):
    cert=GeneralCertificate(u);a,h=u.integrate(z0,Nlow,T,dt);bad=cert.diagnostic(a,h,z0,Nlow)
    bad['pass']=bad['Y_initial_tail']<=1e-18 and bad['C_N']>=bad['threshold'] and bad['residual_fraction']>=.99 and bad['F_integral']>1e-18 and not bad['certificate_pass']
    candidates=[16,32,64] if u.dim==256 else [128,512,1024,2048];attempts=[];selected=False
    for N in candidates:
        if N<=Nlow or N>u.dim//4:continue
        a,h=u.integrate(z0,N,T,dt);res=cert.diagnostic(a,h,z0,N)
        eligible=res['certificate_pass'] and res['max_nonlinear_vs_linear_relative']>=.05 and res['max_nonlinear_vs_linear_relative_to_initial']>=.05 and (u.dim==256 or res['continuous_L_upper']<=1.2)
        res['eligible_before_reference']=bool(eligible);attempts.append(res);print('adaptive',u.dim,N,res['C_N_continuous_upper'],res['threshold'],eligible,flush=True)
        if eligible:selected=bool(bad['pass']);break
    res['selected_before_reference']=selected
    # Full matrix-free reference only AFTER the decision; never used to choose N.
    full,_=u.full_rk(z0,T,h/2);res['max_relative_l2']=maximum_relative(a@u.V[:,:N].T,full[::2]);res['reference_check_pass']=res['max_relative_l2']<=1e-3
    out=dict(insufficient_cut=bad,adaptation_attempts=attempts,rescue=res,adaptation_uses_full_reference=False,adaptation_rule='ascending predeclared cuts, first certificate and nonlinear gates before reference',pass_=selected and res['reference_check_pass']);out['pass']=out['pass_'];return out,full,h,cert

def smoke(M,device='cpu',spectral_cache=None):
    u,truth,fit,rootv,z0,Nlow=setup_universe(M,(16,16,8),device,spectral_cache);g=u.grid;A=u.A;T=16.;dt=.05
    print('production full-spectrum preflight',u.dim,'kappa',u.kappa,'beta',u.beta,flush=True)
    t2,full,h,cert=adaptive_certificate(u,z0,Nlow,T,dt)
    # Same production parameters, full matrix-free trajectory. All 8192 modal
    # coefficients participate in the measured L and continuous enclosure.
    a=full@u.V;linear=(a[0]*torch.exp(-torch.arange(len(a),device=device,dtype=DT)[:,None]*(h/2)*u.nu*u.lam))@u.V.T
    nd=(full-linear).norm(dim=1);Lor=(a.abs()*u.weights*(1+u.weights)).sum(1);Lc=torch.cat([cert.cross(x,u.dim) for x in a.split(32)]);Ls=torch.maximum(Lor,Lc);L_integral=float(torch.trapezoid(Ls,dx=h/2))
    # A posteriori continuous enclosure of the full matrix-free RK4 path.
    # Use its samples at production step h, derivatives evaluated from the same ODE.
    upper=cert.bound(a[::2],h,z0,u.dim);del a,linear
    c=connection_checks(u);act=activity(u,z0);G=rotations(g.size,4,.7,60,device);G[::7,:,0]*=-1;ug=u.gauge(G);gt=lambda z:u.gauge_transform(z,G);test=rand((8,u.dim),55,device);test=test/test.norm(dim=1,keepdim=True);flat=eye(4,device).expand_as(A).clone();uf=Universe(g,flat,M,u.section,u.gamma,u.nu,u.kappa,False);ufg=Universe(g,flat,ug.M,ug.section,u.gamma,u.nu,u.kappa,False);flaterr=rel(ufg.L(gt(test)),gt(uf.L(test)));gerr=rel(ug.L(gt(test)),gt(u.L(test)))
    r=dict(total_modes=u.dim,edges=len(g.edges),plaquettes=len(g.plaquettes),matrix_free=True,full_spectrum_computed=True,spectrum_cache_revalidated=spectral_cache is not None,fit=fit['pass'],connection=c,activity=act,T=T,dt=h/2,nu=u.nu,gamma=u.gamma,kappa=u.kappa,N_low=Nlow,initial_norm=float(norm(z0)),L_integral=L_integral,L_integral_continuous_upper=upper['continuous_L_upper'],exp_6L=math.exp(6*L_integral),exp_6L_upper=math.exp(6*upper['continuous_L_upper']),bilinear_beta=u.beta,lambda_analytic_lower=u.lam_lower,beta_limit=128*u.lam_lower,max_nonlinear_vs_linear_relative=float((nd/full.norm(dim=1)).max()),max_nonlinear_vs_linear_relative_to_initial=float(nd.max()/norm(z0)),flat_reset_gauge_operator_error=flaterr,gauge_operator_error=gerr,model_weight_reads=0,certificate=t2,continuous_full_bound=upper)
    r['pass']=u.dim==8192 and fit['pass'] and c['pass'] and act['pass'] and r['L_integral_continuous_upper']<=1.2 and r['exp_6L_upper']<1500 and r['bilinear_beta']<=r['beta_limit'] and min(r['max_nonlinear_vs_linear_relative'],r['max_nonlinear_vs_linear_relative_to_initial'])>=.05 and flaterr>.05 and gerr<1e-12 and t2['pass'];return r

def run_tests(root,device='cpu',stress=True,run_smoke=True):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);device=torch.device(device);torch.set_num_threads(2);torch.set_default_dtype(DT);start=time.monotonic();cuda=device.type=='cuda';shape=(16,16,8) if cuda else (4,4,4)
    report=dict(schema='ni-4d-universe/pure-core/v3.1',build=BUILD,device=str(device),gpu=torch.cuda.get_device_name(device) if cuda else None,torch_version=str(torch.__version__),precision='float64',scope='general full-3D finite gauge-Weil nonlinear flow with fixed invertible local polynomial regularization; separate M4 finite bootstrap, no NS theorem claim',original_NS_theorem_applicable=False,model_weight_reads=0,tests={},recovery=False,math_source_sha256=math_source_hashes())
    assert report['math_source_sha256']['original/Natura_M2_Weil_45dps_Reconstruction.py']=='9519c3e8c9527653295e8dc0d1a6915d90285d38435f49fd973908896b8ce58c'
    def checkpoint():atomic_json(root/RECEIPT,report)
    def record(k,v):report['tests'][k]=v;checkpoint();print(k,v['pass'],flush=True)
    M,report['M2']=checked_gram(device,4,'1.0');u,truth,fit,rootv,z0,Nlow=setup_universe(M,shape,device);g=u.grid;A=u.A;s=u.section
    report['lattice']=dict(shape=shape,sites=g.size,edges=len(g.edges),plaquettes=len(g.plaquettes),total_modes=u.dim,nu=u.nu,gamma=u.gamma,kappa=u.kappa,polynomial_steps=u.smooth_steps,polynomial_delta=u.smooth_delta,polynomial_min_gain=float(u.filter.min()),polynomial_max_gain=float(u.filter.max()),matrix_free_evolution=True,spectral_dense_assembly_bytes=u.dim*u.dim*8)
    cc=connection_checks(u);fit['coercivity']=cc;fit['pass']=fit['pass'] and cc['pass'];record('4_gauge_optimization',fit)
    act=activity(u,z0);report['initial_activity']=act;report['lattice']['initial_norm']=float(norm(z0));T=16.;dt=.05 if cuda else .025
    t2,full,dt,cert=adaptive_certificate(u,z0,Nlow,T,dt);res=t2['rescue'];bad=t2['insufficient_cut'];selected=res['selected_before_reference'] and act['pass'];t2['pass']=t2['pass'] and act['pass'];record('2_certificate',t2);del full
    eig_num=0.;eig_den=0.
    for i in range(0,u.dim,64):
        V=u.V[:,i:i+64].T;lv=u.lam[i:i+64,None]*V;eig_num+=float((u.L(V)-lv).square().sum());eig_den+=float(lv.square().sum())
    orth=float(norm(u.V.T@u.V-eye(u.dim,device))/math.sqrt(u.dim));test=rand((8,u.dim),55,device);test=test/test.norm(dim=1,keepdim=True);semi=rel(u.transfer(u.transfer(test,.07),.11),u.transfer(test,.18));q=torch.exp(-.07*u.nu*u.lam);logerr=rel(-q.log()/.07,u.nu*u.lam);skew=float((test*u.B(test,test)).sum(1).abs().max());form=abs(float(test[0]@u.HA(test[0]))-2*float(g.action(test[0],A)))/abs(float(test[0]@u.HA(test[0])))
    t1=dict(spectral_eigen_residual=math.sqrt(eig_num/eig_den),spectral_orthogonality=orth,semigroup_relative=semi,log_generator_relative=logerr,random_skew_max=skew,quadratic_form_relative=form,**{k:res[k] for k in ('pointwise_energy_identity_relative','integrated_energy_balance_relative','skew_inner_product_max','energy_monotone','max_nonlinear_vs_linear_relative','max_nonlinear_vs_linear_relative_to_initial')});t1['pass']=selected and max(t1[k] for k in ('spectral_eigen_residual','spectral_orthogonality','semigroup_relative','log_generator_relative','random_skew_max','quadratic_form_relative','skew_inner_product_max'))<1e-12 and max(t1['pointwise_energy_identity_relative'],t1['integrated_energy_balance_relative'])<1e-8 and t1['energy_monotone'];record('1_energy_semigroup',t1)
    G=rotations(g.size,4,.7,60,device);G[::7,:,0]*=-1;ug=u.gauge(G);gt=lambda z:u.gauge_transform(z,G);flat=eye(4,device).expand_as(A).clone();uf=Universe(g,flat,M,s,u.gamma,u.nu,u.kappa,False);ufg=Universe(g,flat,ug.M,ug.section,u.gamma,u.nu,u.kappa,False);px=g.x[g.plaquettes[:,0]]
    v43=dict(gauge_operator_error=rel(ug.L(gt(test)),gt(u.L(test))),gauge_nonlinearity_error=rel(ug.B(gt(test),gt(test)),gt(u.B(test,test))),gauge_holonomy_error=rel(g.holonomy(ug.A),G[px]@g.holonomy(A)@G[px].transpose(-1,-2)),flat_reset_gauge_operator_error=rel(ufg.L(gt(test)),gt(uf.L(test))),flat_reset_gauge_nonlinearity_error=rel(ufg.B(gt(test),gt(test)),gt(uf.B(test,test))),flat_transport_error=rel(flat,truth),curved_transport_error=rel(A,truth),gauge_section_error=rel(g.smooth_section(ug.A,G[0]@rootv),ug.section));v43['pass']=max(v43[k] for k in ('gauge_operator_error','gauge_nonlinearity_error','gauge_holonomy_error','gauge_section_error'))<1e-12 and v43['flat_reset_gauge_operator_error']>.05 and v43['flat_reset_gauge_nonlinearity_error']>1e-2 and v43['flat_transport_error']>v43['curved_transport_error'];del uf,ufg
    ui=Universe(g,A,eye(4,device),s,u.gamma,u.nu,u.kappa);zi,_=ui.full_rk(z0,2,.025);zu,_=u.full_rk(z0,2,.025);ev,V=torch.linalg.eigh(M);ev[0]=-ev[0];rejected=False
    try:Universe(g,A,(V*ev)@V.T,s,u.gamma,u.nu,u.kappa,False)
    except ValueError:rejected=True
    m2=dict(identity_spectrum_relative=rel(ui.lam,u.lam),identity_gap_relative=abs(float(ui.lam[0]/u.lam[0]-1)),identity_trajectory_relative=rel(zi[-1],zu[-1]),negative_test_min_eigenvalue=float(ev[0]),negative_metric_rejected=rejected);m2['pass']=min(m2['identity_spectrum_relative'],m2['identity_gap_relative'],m2['identity_trajectory_relative'])>1e-2 and rejected;del ui,zi,zu
    old=u.nu;u.nu=1.;stressz=.02*test[0];E0=float(stressz@stressz)
    def euler(step):
        z=stressz.clone();peak=1.
        for i in range(round(T/step)):
            z=z-step*(u.nu*u.L(z)+u.B(z,z));ratio=float(z@z)/E0
            if not math.isfinite(ratio):return dict(peak_energy_ratio=peak,stopped=True,stop_time=(i+1)*step,nonfinite=True,dt=step)
            peak=max(peak,ratio)
            if peak>100:return dict(peak_energy_ratio=peak,stopped=True,stop_time=(i+1)*step,nonfinite=False,dt=step)
        return dict(peak_energy_ratio=peak,stopped=False,stop_time=T,nonfinite=False,dt=step)
    coarse=euler(.5);fine=euler(.01);ea,_=u.integrate(stressz,u.dim,T,.5);peak=float(ea.square().sum(1).max()/ea[0].square().sum());u.nu=old;del ea
    m4=dict(coarse_euler=coarse,stable_euler_control=fine,same_step_semigroup_peak_energy_ratio=peak,scope='same-step stability negative control; not intrinsic superiority over all numerical methods',certificate_detected_insufficient_cut=bad['pass'],adaptive_rescue=selected);m4['pass']=coarse['stopped'] and not fine['stopped'] and peak<=1+1e-10 and t2['pass'];t3=dict(V43=v43,M2=m2,M4=m4);t3['pass']=all(x['pass'] for x in t3.values());record('3_ablation',t3)
    bridge=UniverseBridge(u);widths=[u.dim//2,u.dim*3//4,u.dim,u.dim*7//8,u.dim*5//8];layers=[rand((w,),80+i,device) for i,w in enumerate(widths)];layers=[h/norm(h) for h in layers];fields=torch.stack([bridge.embed(h) for h in layers]);reads=[bridge.read(z,w) for z,w in zip(fields,widths)];embed=max(rel(v,h) for v,h in zip(reads,layers));cos=min(float(v@h/norm(v)/norm(h)) for v,h in zip(reads,layers));bg=UniverseBridge(u.gauge(G,transport_basis=True));gembed=max(rel(bg.embed(h),gt(z)) for h,z in zip(layers,fields))
    initial=.033*fields[2];BT=1.;bdt=.005;state=root/'PURE_CORE_STATE.safetensors';bridge.save(state,initial,fields,widths,BT,bdt);loaded,d=UniverseBridge.load(state,device)
    replay,h=loaded.evolve(d['initial'],BT,bdt);original,_=bridge.evolve(initial,BT,bdt);gpath,_=bg.evolve(gt(initial),BT,bdt)
    reference,_=u.full_rk(initial,BT,bdt/4);ref=maximum_relative(replay,reference[::4]);del reference
    rg=maximum_relative(gpath,gt(original));roundtrip=maximum_relative(replay,original);readerr=max(rel(loaded.read(z,w),h) for z,w,h in zip(d['fields'],widths,layers));op=rel(loaded.u.L(test),u.L(test));transfer=rel(loaded.u.transfer(test,.1),u.transfer(test,.1));t5=dict(layer_widths=widths,embed_l2=embed,min_cosine=cos,gauge_embedding_relative=gembed,roundtrip_read_l2=readerr,autonomous_reference_relative=ref,gauge_trajectory_relative=rg,trajectory_roundtrip_relative=roundtrip,operator_roundtrip_relative=op,transfer_roundtrip_relative=transfer,autonomous_T=BT,autonomous_dt=bdt,reference_dt=bdt/4,external_forcing=0,target_reads_during_evolution=0,state_file=state.name,state_bytes=state.stat().st_size,state_sha256=file_sha(state),scope='independent synthetic vectors, spectral isometry; autonomous full ODE from saved initial only');t5['pass']=cos>=.999999 and max(embed,gembed)<1e-12 and max(readerr,ref,rg,roundtrip,op,transfer)<1e-10;record('5_bridge',t5)
    if not cuda and run_smoke:report['production_matrix_free_smoke']=smoke(M,device)
    report['five_tests_elapsed_seconds']=time.monotonic()-start;report['status']='COMPLETED_FIVE_TESTS';checkpoint()
    if stress:return finish_stress(root,report,device)
    return report

def finish_stress(root,report,device):
    if report.get('math_source_sha256')!=math_source_hashes() or len(report.get('tests',{}))!=5:raise RuntimeError('stale/incomplete tests')
    st=time.monotonic();_,r=checked_gram(device,16,'.25');report['M2_stress_n16']=r;report['stress_elapsed_seconds']=time.monotonic()-st;report['elapsed_seconds']=report['five_tests_elapsed_seconds']+report['stress_elapsed_seconds'];report['recovery']=all(t['pass'] for t in report['tests'].values()) and r['positive'] and (report['device']=='cuda' or report.get('production_matrix_free_smoke',{}).get('pass') is True);report['status']='COMPLETED';atomic_json(Path(root)/RECEIPT,report);return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--out',default='local_v3_1');p.add_argument('--skip-stress',action='store_true');p.add_argument('--resume-stress',action='store_true');p.add_argument('--skip-smoke',action='store_true');args=p.parse_args()
    if args.resume_stress:r=finish_stress(args.out,json.loads((Path(args.out)/RECEIPT).read_text()),args.device)
    else:r=run_tests(args.out,args.device,not args.skip_stress,not args.skip_smoke)
    print('Recovery',r['recovery'],flush=True)
