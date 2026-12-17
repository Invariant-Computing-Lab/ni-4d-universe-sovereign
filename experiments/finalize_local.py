"""Aggregate fresh completed runs only; no fabricated or reused PASS."""
from sovereign_local import ROOT,locks
import json,torch
from sovereign_gpu import safe

def read(name):return json.loads((ROOT/name).read_text())
def write(name,d):(ROOT/name).write_text(json.dumps(safe(d),indent=2,allow_nan=False))
if __name__=='__main__':
 a=read('LOCAL_A_INTERIM.json');b=read('LOCAL_B_INTERIM.json');sa=read('LOCAL_STIFF_A_INTERIM.json');sb=read('LOCAL_STIFF_B_INTERIM.json');prod=read('LOCAL_PRODUCTION_PATH_TESTS.json');det=read('LOCAL_DETACHED_HOTFIX_TESTS.json');g=a['geometry_validation'];hold=a['geometry_test'];ood=a['geometry_ood'];aa=a['section_A'];post=locks()
 gates={'locked_sources':a['sha256_before']==a['sha256_after']==post,'A0':aa['A0']['pass_'],'A1':aa['A1']['pass_'],'A2':aa['A2']['pass_'],'A3':aa['A3']['pass_'],'geometry':all(x['holdout_Q_compiled']<x['holdout_Q_identity'] for x in (g,hold,ood)) and g['orthogonality_error']<1e-12 and g['holonomy_rms']>1e-6,'matched_dof':b['matched_dof'],'sovereign_stable':b['sovereign_stable'],'gauge_ood':b['gauge_pass'],'detached_mocks':det['pass_']}
 checks={'A0':sa['A0']['pass_'],'A3':sa['A3']['pass_'],'matched_dof':sb['matched_dof'],'sovereign_stable':sb['sovereign_stable'],'all_eight_training_finite':all(v['nonfinite_training_or_validation_events']==0 and v['optimizer_steps_completed']==500 for v in sb['models'].values()),'gauge_ood':sb['gauge_pass']}
 stiff=dict(scope='256-dim synthetic CPU only, N=16; Student-t scaling, tensor norm 56.5; 1000 steps both dtypes',checks=checks,pass_=all(checks.values()),section_A=sa,section_B=sb)
 normal_training_complete=all(v['nonfinite_training_or_validation_events']==0 and v['optimizer_steps_completed']==500 for v in b['models'].values())
 report=dict(torch_version=torch.__version__,normal_training_protocol_pass=normal_training_complete,scope='256-dim synthetic CPU, N=16, not OLMoE, CUDA or Modal; local real-model gate substituted by offline mock as in V1.2.2',sha256_before=a['sha256_before'],sha256_after=post,geometry_validation=g,geometry_test=hold,geometry_ood=ood,section_A=aa,section_B=b,gates=gates,local_pass=all(gates.values()),production_authorized=all(gates.values()) and normal_training_complete and stiff['pass_'] and prod['pass_'] and det['pass_'])
 write('LOCAL_STIFF_STRESS_TESTS.json',stiff);write('LOCAL_SOVEREIGN_PUBLICATION_TESTS.json',report);print(gates,checks,report['production_authorized'])
