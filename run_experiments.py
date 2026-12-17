#!/usr/bin/env python3
"""Independent replay entry point; no automatic Modal deployment or paid services."""
import argparse,json,os,shutil,subprocess,sys,zipfile,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT/'provenance'/'NI_4D_UNIVERSE_SOVEREIGN_PUBLICATION_V1_3.zip'
def stage(out):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(ARCHIVE) as z:
        m=json.loads(z.read('PACKAGE_SHA256.json'))
        if not all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in m.items()):raise ValueError('archive integrity')
        for k in z.namelist():
            if k.endswith('.py') or k in ('SOURCE_LOCKS.json','LOCAL_CORE_FIXTURE.safetensors'):
                dst=out/k;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(z.read(k))
    return out
def local(out,full):
    out=stage(out)
    def call(*args):subprocess.run([sys.executable,'-B',*args],cwd=out,check=True)
    call('test_detached_client.py');call('test_production_cpu.py')
    if full:
        for part in ('A','B','stiff'):call('test_publication.py',part)
        call('finalize_local.py')
        r=json.loads((out/'LOCAL_SOVEREIGN_PUBLICATION_TESTS.json').read_text());print('Full fixture result:',r['gates']);return 0 if r['production_authorized'] else 1
    r=json.loads((out/'LOCAL_PRODUCTION_PATH_TESTS.json').read_text());d=json.loads((out/'LOCAL_DETACHED_HOTFIX_TESTS.json').read_text());print('CPU controls:',r['checks'],d['checks']);return 0 if r['pass_'] and d['pass_'] else 1
def real(out,state,cache,download,device):
    state=Path(state).resolve();cache=Path(cache).resolve();out=stage(out);sys.path.insert(0,str(out));os.chdir(out)
    import torch
    from sovereign_gpu import capture_real,a2_production,safe,atomic_json,source_hashes
    from universe_4d_pure_core import UniverseBridge
    from step2_v31_audit import digest,load_sealed,audit_spectrum,SEALED_SHA,SEALED_BYTES
    from step2_v2_core import geometry,geometry_holdout
    from sovereign_local import section_a
    from publication_models import section_b_publication,save_checkpoint
    from weil_metric import checked_gram
    import time
    start=time.monotonic();torch.set_num_threads(4);torch.manual_seed(711);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    before=source_hashes();sha=digest(state);historical=sha==SEALED_SHA
    if historical:sealed,meta=load_sealed(state,device)
    else:
        bridge,_=UniverseBridge.load(state,device);sealed=bridge.u;del bridge,_
        if tuple(sealed.grid.shape)!=(16,16,8) or sealed.dim!=8192:raise ValueError('Full-scale state required')
        spec=audit_spectrum(sealed)
        if not spec['pass_']:raise ValueError('fresh state spectrum invalid')
        meta=dict(sha256=sha,bytes=state.stat().st_size,dim=sealed.dim,local_fixture=False,recomputed_spectrum=False,**spec)
    M,m2=checked_gram(device);m2['sealed_metric_error']=float((sealed.M-M).abs().max());assert m2['sealed_metric_error']<1e-12
    lock=json.loads((out/'SOURCE_LOCKS.json').read_text());report=dict(schema='independent-reproduction/v1',historical_sealed_replay=historical,source_sha256_before=before,sealed_state=meta,M2=m2,full_model_training_steps=0,scientific_pass=False,stage='started')
    def cp(stage):report.update(stage=stage,elapsed_seconds=time.monotonic()-start);atomic_json(out/'progress.json',safe(report));print(stage,flush=True)
    cp('sealed_verified')
    if download:
        from huggingface_hub import snapshot_download
        from datasets import load_dataset
        snapshot_download(lock['model'],revision=lock['revision'],cache_dir=str(cache/'hub'))
        for split in lock['splits']:load_dataset(lock['dataset'],'wikitext-2-raw-v1',split=split,revision=lock['dataset_revision'],cache_dir=str(cache/'datasets'))
    os.environ.update(HF_HOME=str(cache),HF_HUB_CACHE=str(cache/'hub'),HF_DATASETS_CACHE=str(cache/'datasets'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    data,source=capture_real(cache,device);report['sources']=source;cp('olmoe_captured')
    train,val,test=(data[k] for k in ('train','validation','test'));f,g,aud,A=geometry(sealed,train[:9],val[:9],64);h=geometry_holdout(sealed,A,test[:9]);o=geometry_holdout(sealed,A,test[8:13]);report.update(geometry_validation=g,geometry_test=h,geometry_ood=o,physics=aud,N_flow=64);cp('geometry_compiled')
    a=section_a(sealed,f,aud,A,test,a2_fn=a2_production);report['section_A']=a;cp('part_A_done')
    report['best_checkpoint_artifacts']={};report['section_B_partial']={}
    def ck(name,m,frame,metadata):
        result=save_checkpoint(out/(name+'.safetensors'),m,frame,metadata);report['best_checkpoint_artifacts'][name]=result;cp('trained_'+name);return result
    def on_model(name,result):report['section_B_partial'][name]=result;cp('model_done_'+name)
    b=section_b_publication(sealed,f,train,val,test,on_model=on_model,on_checkpoint=ck);report['section_B']=b;report.pop('section_B_partial');cp('part_B_done')
    report['source_sha256_after']=source_hashes();report['sealed_state_rehash_verified']=digest(state)==sha;report['source_rehash_verified']=before==report['source_sha256_after'];report['gates']={'locked_sources':report['source_rehash_verified'] and report['sealed_state_rehash_verified'],'real_model_and_tokens':source['zero_synthetic_production_inputs'],**{k:a[k]['pass_'] for k in ('A0','A1','A2','A3')},'geometry':all(i['holdout_Q_compiled']<i['holdout_Q_identity'] for i in (g,h,o)) and g['orthogonality_error']<1e-12 and g['holonomy_rms']>1e-6,'matched_dof':b['matched_dof'],'sovereign_stable':b['sovereign_stable'],'gauge_ood':b['gauge_pass']};report['scientific_pass']=all(report['gates'].values()) and b['training_protocol_pass'];report['status']='COMPLETED';report['epistemic_scope']='Independent replay: fresh state is not the original sealed artifact; actual model trajectories only.';cp('completed');atomic_json(out/'INDEPENDENT_RECEIPT.json',safe(report));print('Gates:',report['gates']);return 0 if report['scientific_pass'] else 1
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
 q=s.add_parser('local');q.add_argument('--out',required=True);q.add_argument('--full',action='store_true')
 q=s.add_parser('real');q.add_argument('--out',required=True);q.add_argument('--state',required=True);q.add_argument('--cache',required=True);q.add_argument('--download',action='store_true');q.add_argument('--device',choices=['cuda','cpu'],default='cuda')
 a=p.parse_args();sys.exit(local(a.out,a.full) if a.cmd=='local' else real(a.out,a.state,a.cache,a.download,a.device))
