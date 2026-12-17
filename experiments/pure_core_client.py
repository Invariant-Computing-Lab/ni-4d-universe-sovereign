"""Detached submission; recovery never submits or cancels a GPU call."""
import json,os,tempfile,time
from pathlib import Path
BUILD='NI-4D-UNIVERSE-SOVEREIGN-PUBLICATION-V1.3';APP_NAME='ni-4d-universe-sovereign-final';FUNCTION='sovereign_publication_v1_3';VOL='ni-4d-universe-vol'
RECEIPT='NI_4D_UNIVERSE_SOVEREIGN_PUBLICATION_V1_3_RECEIPT.json';EXECUTION='MODAL_SOVEREIGN_PUBLICATION_V1_3_GPU';RUNS='sovereign_publication_v1_3/runs'
JOURNAL='NI_ACTIVE_CALL.json'
def atomic_json(path,obj):
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def valid_id(rid):
    return isinstance(rid,str) and len(rid)==32 and all(c in '0123456789abcdef' for c in rid)
def read_journal(root):
    j=json.loads((root/JOURNAL).read_text(encoding='utf-8'))
    if j.get('build')!=BUILD or not valid_id(j.get('request_id')):raise RuntimeError('Invalid journal')
    return j
def submit(root,rid,spawn):
    if not valid_id(rid):raise ValueError('Invalid request ID')
    j=dict(build=BUILD,request_id=rid,call_id=None,state='submission_unknown',created=time.time())
    # Exclusive reservation is durable BEFORE sending any RPC; never repeat ambiguous submission.
    with (root/JOURNAL).open('x',encoding='utf-8') as f:
        json.dump(j,f,indent=2);f.flush();os.fsync(f.fileno())
    print('Submitting detached request:',rid,flush=True)
    fc=spawn(rid)
    j.update(call_id=fc.object_id,state='submitted');atomic_json(root/JOURNAL,j)
    print('Submitted:',fc.object_id,'\nSafe to close CMD. Use NI_4D_UNIVERSE_RECOVER.cmd later.',flush=True)
    return j

def accept(root,j,result):
    if not isinstance(result,dict) or result.get('build')!=BUILD or result.get('request_id')!=j['request_id'] or result.get('execution')!=EXECUTION or result.get('app')!=APP_NAME or result.get('volume')!=VOL or result.get('status') not in ('COMPLETED','FAILED') or not isinstance(result.get('recovery'),bool):
        raise ValueError('Invalid/stale final receipt')
    atomic_json(root/RECEIPT,result);j.update(state='terminal',status=result['status'],recovery=result['recovery']);atomic_json(root/JOURNAL,j)
    print('RECEIPT:',root/RECEIPT,'STATUS:',result['status'],'RECOVERY:',result['recovery'],flush=True);return result

def recover(root,read_remote,poll):
    j=read_journal(root);prefix=RUNS+'/'+j['request_id']+'/'
    # Volume persists even when the call result expires; no GPU needed.
    try:return accept(root,j,json.loads(read_remote(prefix+RECEIPT)))
    except Exception as e:print('Final Volume receipt not available/verified:',str(e)[:300],flush=True)
    try:
        progress=json.loads(read_remote(prefix+'progress.json'))
        if progress.get('request_id')!=j['request_id']:raise ValueError('Wrong progress request')
        atomic_json(root/'NI_LAST_PROGRESS.json',progress);print('Last committed stage:',progress.get('stage'),flush=True)
    except Exception as e:print('Progress unavailable:',str(e)[:300],flush=True)
    if j.get('call_id'):
        try:return accept(root,j,poll(j['call_id']))
        except Exception as e:print('No verified terminal result:',type(e).__name__,str(e)[:400],flush=True)
    print('No new GPU call submitted. Check Modal dashboard and run RECOVER again later. Never delete journal while call status is uncertain.',flush=True)
    return None

def main():
    import modal,sys
    root=Path(__file__).resolve().parent
    if sys.argv[1:]==['--recover']:
        vol=modal.Volume.from_name(VOL,create_if_missing=False)
        recover(root,lambda path:b''.join(vol.read_file(path)),lambda cid:modal.FunctionCall.from_id(cid).get(timeout=0))
    elif not sys.argv[1:]:submit(root,os.environ['NI_4D_REQUEST_ID'],modal.Function.from_name(APP_NAME,FUNCTION).spawn)
    else:raise ValueError('Invalid arguments')
if __name__=='__main__':main()
