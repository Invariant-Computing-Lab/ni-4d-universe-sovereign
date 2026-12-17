"""Offline orchestration regressions; no network, no GPU."""
import json,tempfile
from pathlib import Path
from types import SimpleNamespace
from pure_core_client import submit,recover,read_journal,BUILD,EXECUTION,APP_NAME,VOL,RECEIPT,JOURNAL

def tests():
    checks={};rid='a'*32;calls=[]
    def spawn(r):calls.append(r);return SimpleNamespace(object_id='fc-test')
    def missing(p):raise FileNotFoundError(p)
    def pending(c):raise TimeoutError('pending')
    def final(r):return dict(build=BUILD,request_id=r,execution=EXECUTION,app=APP_NAME,volume=VOL,status='COMPLETED',recovery=False)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);j=submit(root,rid,spawn);checks['call_id_saved']=read_journal(root)['call_id']=='fc-test'
        try:submit(root,rid,spawn)
        except FileExistsError:checks['duplicate_blocked']=len(calls)==1
        checks['pending_recovery_no_spawn']=recover(root,missing,pending) is None and len(calls)==1
        def progress(p):
            if p.endswith('progress.json'):return json.dumps(dict(request_id=rid,stage='geometry_compiled')).encode()
            raise FileNotFoundError(p)
        recover(root,progress,pending);checks['progress_recovered']=json.loads((root/'NI_LAST_PROGRESS.json').read_text())['stage']=='geometry_compiled'
        checks['stale_rejected']=recover(root,lambda p:json.dumps(final('b'*32)),pending) is None and not (root/RECEIPT).exists()
        checks['volume_final_recovered']=recover(root,lambda p:json.dumps(final(rid)),pending)==final(rid) and read_journal(root)['state']=='terminal'
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        def broken(r):raise ConnectionError('simulated disconnect')
        try:submit(root,rid,broken)
        except ConnectionError:checks['ambiguous_submission_journal']=read_journal(root)['state']=='submission_unknown'
        try:submit(root,rid,spawn)
        except FileExistsError:checks['ambiguous_duplicate_blocked']=len(calls)==1
        checks['unknown_call_volume_recovery']=recover(root,lambda p:json.dumps(final(rid)),pending)==final(rid)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);submit(root,rid,spawn)
        checks['call_id_fallback']=recover(root,missing,lambda c:final(rid))==final(rid)
    assert all(checks.values()) and len(checks)==10,checks
    return checks
if __name__=='__main__':
    checks=tests();Path(__file__).with_name('LOCAL_DETACHED_HOTFIX_TESTS.json').write_text(json.dumps(dict(scope='offline mock only; no live Modal or GPU',checks=checks,pass_=all(checks.values())),indent=2));print(checks)
