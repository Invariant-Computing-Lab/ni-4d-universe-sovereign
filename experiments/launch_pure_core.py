"""Call legacy launch.environment only for credentials. No old deploy function is invoked."""
import importlib.util,importlib.metadata,os,sys,subprocess,getpass,hashlib,json,uuid,ast,time
from pathlib import Path
from collections.abc import Mapping

def load_environment():
    old=Path.home()/'Downloads'/'NI_V5_MODAL_TEK_PAKET'/'launch.py'
    if not old.is_file():raise FileNotFoundError(str(old))
    # No write to old directory. Import only; existing launch.py must be import-safe.
    sys.dont_write_bytecode=True;sys.path.insert(0,str(old.parent));cwd=Path.cwd();os.chdir(old.parent)
    try:
        spec=importlib.util.spec_from_file_location('ni_existing_launch_environment',old);launch=importlib.util.module_from_spec(spec);sys.modules[spec.name]=launch;spec.loader.exec_module(launch)
        result=launch.environment()
        if result is not None:
            if not isinstance(result,Mapping):raise TypeError('launch.environment() must return environment mapping or mutate os.environ')
            # Only copy Modal variables; no Drive or model configuration.
            os.environ.update({str(k):str(v) for k,v in result.items() if v is not None and (str(k).startswith('MODAL_'))})
    finally:os.chdir(cwd);sys.path.pop(0)

BUILD='NI-4D-UNIVERSE-SOVEREIGN-PUBLICATION-V1.3';RECEIPT='NI_4D_UNIVERSE_SOVEREIGN_PUBLICATION_V1_3_RECEIPT.json';FUNCTION='sovereign_publication_v1_3'
def preflight(root):
    manifest=json.loads((root/'PACKAGE_SHA256.json').read_text(encoding='utf-8'))
    required={'LOCAL_STIFF_STRESS_TESTS.json','publication_models.py','test_publication.py','finalize_local.py','cayley_v12.py','modal_sovereign_final.py','sovereign_gpu.py','sovereign_local.py','universe_4d_pure_core.py','step2_v31_audit.py','step2_v2_core.py','launch_pure_core.py','pure_core_client.py','NI_4D_UNIVERSE_DEPLOY.cmd','NI_4D_UNIVERSE_RECOVER.cmd','LOCAL_SOVEREIGN_PUBLICATION_TESTS.json','LOCAL_CORE_FIXTURE.safetensors','LOCAL_DETACHED_HOTFIX_TESTS.json','LOCAL_PRODUCTION_PATH_TESTS.json','test_production_cpu.py','SOURCE_LOCKS.json','weil_metric.py','original/Natura_M2_Weil_45dps_Reconstruction.py','test_detached_client.py'}
    if not required.issubset(manifest):raise RuntimeError('incomplete Sovereign V1.3 package')
    for name,sha in manifest.items():
        f=root/name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=sha:raise RuntimeError('package mismatch: '+name)
    immutable={'LOCAL_CORE_FIXTURE.safetensors':'af28a36b5b2de8f2aa9485229d94ab09407d6aa953343552dc1832ded4f704ef','SOURCE_LOCKS.json':'ab694f15d2ddd8c47f9dabb1bc614e28948fa6c658ff79b9ba89887b3d72b8c2','universe_4d_pure_core.py':'384b78ff3a1e8afbcf19f8fb0d0441db4203f078306ec56370f2da689f18623d','original/Natura_M2_Weil_45dps_Reconstruction.py':'9519c3e8c9527653295e8dc0d1a6915d90285d38435f49fd973908896b8ce58c','step2_v31_audit.py':'3404d165fd22c8f464ebb4cdd9a89436f33532fc585cd03b01e6f0871106da8b'}
    if any(manifest.get(k)!=v for k,v in immutable.items()):raise RuntimeError('sealed source mismatch')
    tree=ast.parse((root/'modal_sovereign_final.py').read_text());functions={n.name for n in tree.body if isinstance(n,ast.FunctionDef)}
    if functions!={FUNCTION}:raise RuntimeError('wrong Modal module')
    local=json.loads((root/'LOCAL_SOVEREIGN_PUBLICATION_TESTS.json').read_text())
    if not (local.get('local_pass') is True and local.get('production_authorized') is True and len(local.get('gates',{}))==10 and all(v is True for v in local['gates'].values())):raise RuntimeError('local 10/10 acceptance failed')
    stiff=json.loads((root/'LOCAL_STIFF_STRESS_TESTS.json').read_text())
    if not (stiff.get('pass_') is True and len(stiff.get('checks',{}))==6 and all(v is True for v in stiff['checks'].values())):raise RuntimeError('stiff stress acceptance failed')
    mocks=json.loads((root/'LOCAL_DETACHED_HOTFIX_TESTS.json').read_text())
    if not (mocks.get('pass_') and len(mocks['checks'])==10 and all(mocks['checks'].values())):raise RuntimeError('detached checks failed')
    extra=json.loads((root/'LOCAL_PRODUCTION_PATH_TESTS.json').read_text())
    if not (extra.get('pass_') and len(extra['checks'])==10 and all(extra['checks'].values())):raise RuntimeError('production CPU path checks failed')
    print('One-shot modal operators only. A100 hard timeout 480s. Listed reservation estimate USD 0.431 for 495s, before startup/bursts. Verify available credit; 3.5-4.5 min is NOT guaranteed.',flush=True)
    print(BUILD+': integrity OK; expected function '+FUNCTION,flush=True)
def main():
    root=Path(__file__).resolve().parent;os.chdir(root);preflight(root)
    if sys.argv[1:]==['--check']:return
    if sys.argv[1:] not in ([],['--recover']):raise ValueError('only --check, --recover or no arguments')
    if importlib.metadata.version('modal')!='1.7.0':raise RuntimeError('Expected Modal 1.7.0')
    load_environment();preflight(root);os.environ.setdefault('MODAL_ENVIRONMENT','main')
    if sys.argv[1:]==['--recover']:
        subprocess.run([sys.executable,'-B',str(root/'pure_core_client.py'),'--recover'],cwd=root,check=True);return
    if (root/'NI_ACTIVE_CALL.json').exists():raise SystemExit('Existing call journal: use NI_4D_UNIVERSE_RECOVER.cmd; no deployment or new GPU call.')
    rid=uuid.uuid4().hex;os.environ['NI_4D_REQUEST_ID']=rid
    print('Sovereign V1.3 detached; read-only sealed state; A100-80GB, 480s timeout. No automatic retries.',flush=True)
    subprocess.run([sys.executable,'-m','modal','deploy','modal_sovereign_final.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-B',str(root/'pure_core_client.py')],cwd=root,check=True)
if __name__=='__main__':main()
