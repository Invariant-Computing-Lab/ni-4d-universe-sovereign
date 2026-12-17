#!/usr/bin/env python3
"""Verify immutable release bytes and regenerate the experimental numerical ledger."""
import hashlib,json,sys,subprocess,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MANIFEST='RELEASE_SHA256_MANIFEST.json'
LOCKS={
 'core/universe_4d_pure_core.py':'384b78ff3a1e8afbcf19f8fb0d0441db4203f078306ec56370f2da689f18623d',
 'core/original/Natura_M2_Weil_45dps_Reconstruction.py':'9519c3e8c9527653295e8dc0d1a6915d90285d38435f49fd973908896b8ce58c',
 'core/step2_v31_audit.py':'3404d165fd22c8f464ebb4cdd9a89436f33532fc585cd03b01e6f0871106da8b',
 'fixtures/LOCAL_CORE_FIXTURE.safetensors':'af28a36b5b2de8f2aa9485229d94ab09407d6aa953343552dc1832ded4f704ef'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def require(ok,msg):
 if not ok:raise ValueError(msg)
def verify():
 m=json.loads((ROOT/MANIFEST).read_text());files=m['files'];require(MANIFEST not in files,'self hash')
 for name,rec in files.items():
  p=ROOT/name
  require(not Path(name).is_absolute() and '..' not in Path(name).parts and p.is_file() and not p.is_symlink(),name+' missing or unsafe')
  require(p.stat().st_size==rec['bytes'] and sha(p)==rec['sha256'],name+' hash or size mismatch')
 print(f'PASS: {len(files)} manifest files')
 for name,expected in LOCKS.items():require(sha(ROOT/name)==expected,name+' immutable lock failed')
 require(json.loads((ROOT/'provenance/SOURCE_SHA256_LOCKS.json').read_text())==LOCKS,'lock ledger mismatch')
 print('PASS: 4 immutable source/fixture locks')
 for archive in sorted((ROOT/'provenance').glob('*.zip')):
  with zipfile.ZipFile(archive) as z:
   old=json.loads(z.read('PACKAGE_SHA256.json'));require(set(z.namelist())==set(old)|{'PACKAGE_SHA256.json'},archive.name+' inventory')
   for name,expected in old.items():require(hashlib.sha256(z.read(name)).hexdigest()==expected,archive.name+':'+name)
   for name,expected in LOCKS.items():
    internal=name.split('/',1)[1];require(hashlib.sha256(z.read(internal)).hexdigest()==expected,archive.name+': locked '+internal)
   if 'PUBLICATION' in archive.name:
    for name,expected in old.items():
     for parent in ('core','experiments','receipts','fixtures'):
      p=ROOT/parent/name
      if p.is_file():require(sha(p)==expected,'relocated source mismatch: '+str(p))
   print(f'PASS: {archive.name} ({len(old)} original entries)')
 receipt_locks={
  'NI_4D_UNIVERSE_SOVEREIGN_FINAL_V1_2_2_RECEIPT.json':'4c7338cac454394738ea45b42e808edb22aab22946b0676c1d7665f193b5bc61',
  'NI_4D_UNIVERSE_SOVEREIGN_PUBLICATION_V1_3_RECEIPT.json':'8d036d7fbabdc21e67027aecba36008ea85ae6183d0cf58cb224194d2f238197'}
 for name,expected in receipt_locks.items():require(sha(ROOT/'receipts'/name)==expected,name+' immutable receipt lock failed')
 print('PASS: 2 immutable GPU receipt locks')
 fresh=json.loads((ROOT/'receipts/V1_0_1_CPU_BUILD_RECEIPT.json').read_text())
 require(fresh['status']=='PASS' and fresh['dim']==256 and fresh['device']=='cpu' and len(fresh['checks'])==6 and all(fresh['checks'].values()) and fresh['source_hashes_before']==LOCKS==fresh['source_hashes_after'] and sha(ROOT/'fixtures/V1_0_1_CPU_STATE.safetensors')==fresh['state_sha256'],'V1.0.1 CPU build evidence')
 print('PASS: V1.0.1 CPU build 6/6')
 for filename,gates in [('NI_4D_UNIVERSE_SOVEREIGN_FINAL_V1_2_2_RECEIPT.json',10),('NI_4D_UNIVERSE_SOVEREIGN_PUBLICATION_V1_3_RECEIPT.json',9)]:
  r=json.loads((ROOT/'receipts'/filename).read_text());require(sum(r['gates'].values())==gates and len(r['gates'])==10 and r['status']=='COMPLETED',filename+' gates');require(r['sealed_state']['sha256']=='b5c347e4f814077918f5c65467327fbd5e755c55b1adafc4a058474f5c692e65' and r['sealed_state_rehash_verified'] and r['source_rehash_verified'],filename+' seal')
 build=json.loads((ROOT/'receipts/LOCAL_FROM_SCRATCH_BUILD_RECEIPT.json').read_text());require(build['status']=='PASS' and all(build['checks'].values()) and build['recomputed_spectrum'] and sha(ROOT/'fixtures/REBUILT_CPU_STATE.safetensors')==build['state_sha256'],'fresh state evidence')
 for filename in ('RELEASE_REPLAY_PRODUCTION_PATH_TESTS.json','RELEASE_REPLAY_DETACHED_TESTS.json'):
  r=json.loads((ROOT/'receipts'/filename).read_text());require(r['pass_'] and all(r['checks'].values()),filename)
 subprocess.run([sys.executable,'-B',str(ROOT/'paper/generate_paper.py'),'--check'],check=True)
 if '--render-check' in sys.argv:subprocess.run([sys.executable,'-B',str(ROOT/'paper/render_paper.py'),'--check'],check=True)
 print('PASS: release integrity, original receipts, fresh-build evidence and numerical ledger')
if __name__=='__main__':verify()
