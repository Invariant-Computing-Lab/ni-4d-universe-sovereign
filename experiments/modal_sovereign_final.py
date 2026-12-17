"""One-shot isolated Sovereign V1.3, no full-model training."""
import json,time,os,traceback
from pathlib import Path
import modal
BUILD='NI-4D-UNIVERSE-SOVEREIGN-PUBLICATION-V1.3';APP_NAME='ni-4d-universe-sovereign-final';VOL_NAME='ni-4d-universe-vol';FUNCTION='sovereign_publication_v1_3';RECEIPT='NI_4D_UNIVERSE_SOVEREIGN_PUBLICATION_V1_3_RECEIPT.json'
app=modal.App(APP_NAME);volume=modal.Volume.from_name(VOL_NAME,create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('torch==2.5.1',index_url='https://download.pytorch.org/whl/cu124')
       .pip_install('transformers==4.48.3','datasets==3.2.0','accelerate==1.3.0','huggingface_hub==0.28.1','safetensors==0.5.3','mpmath==1.3.0','numpy==1.26.4','pyarrow==19.0.1','pandas==2.2.3','python-dateutil==2.9.0.post0','fsspec==2024.9.0')
       .run_commands('python -m pip check','python -c \'import io, importlib.metadata as md; import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, datasets, transformers, accelerate, huggingface_hub, torch; from transformers import AutoModelForCausalLM, AutoTokenizer; from transformers.models.olmoe.modeling_olmoe import OlmoeForCausalLM; from datasets import Dataset, load_dataset; expected={\'"\'"\'numpy\'"\'"\':\'"\'"\'1.26.4\'"\'"\',\'"\'"\'pyarrow\'"\'"\':\'"\'"\'19.0.1\'"\'"\',\'"\'"\'pandas\'"\'"\':\'"\'"\'2.2.3\'"\'"\',\'"\'"\'datasets\'"\'"\':\'"\'"\'3.2.0\'"\'"\',\'"\'"\'transformers\'"\'"\':\'"\'"\'4.48.3\'"\'"\',\'"\'"\'accelerate\'"\'"\':\'"\'"\'1.3.0\'"\'"\',\'"\'"\'huggingface_hub\'"\'"\':\'"\'"\'0.28.1\'"\'"\',\'"\'"\'fsspec\'"\'"\':\'"\'"\'2024.9.0\'"\'"\',\'"\'"\'python-dateutil\'"\'"\':\'"\'"\'2.9.0.post0\'"\'"\'}; assert all(md.version(k)==v for k,v in expected.items()); assert torch.__version__.startswith(\'"\'"\'2.5.1\'"\'"\'); a=np.arange(3,dtype=np.int64); buf=io.BytesIO(); pq.write_table(pa.Table.from_pandas(pd.DataFrame({\'"\'"\'x\'"\'"\':a})),buf); buf.seek(0); assert pq.read_table(buf)[\'"\'"\'x\'"\'"\'].to_pylist()==[0,1,2]; assert Dataset.from_dict({\'"\'"\'x\'"\'"\':a})[1][\'"\'"\'x\'"\'"\']==1; assert torch.from_numpy(a).tolist()==[0,1,2]; print(\'"\'"\'NI dependency smoke PASS\'"\'"\',expected,flush=True)\'')
       .add_local_python_source('universe_4d_pure_core','step2_v31_audit','step2_v2_core','weil_metric','original','sovereign_local','sovereign_gpu','cayley_v12','publication_models','test_detached_client','pure_core_client')
       .add_local_file('SOURCE_LOCKS.json','/root/SOURCE_LOCKS.json'))
@app.function(image=image,volumes={'/ni-4d-universe':volume},gpu='A100-80GB',cpu=4,memory=32768,timeout=480,scaledown_window=15,min_containers=0,max_containers=1,retries=0)
def sovereign_publication_v1_3(request_id):
    import torch
    from step2_v31_audit import SEALED_REL,SEALED_SHA,SEALED_BYTES,digest
    from sovereign_gpu import experiment,atomic_json,safe,source_hashes,SCOPE
    if len(request_id)!=32 or any(c not in '0123456789abcdef' for c in request_id):raise ValueError('invalid request ID')
    start=time.monotonic();volume.reload();root=Path('/ni-4d-universe');state=root/SEALED_REL;runs=root/'sovereign_publication_v1_3'/'runs';run=runs/request_id
    if runs.exists() and any(runs.iterdir()):raise RuntimeError('Sovereign V1.3 one-shot already attempted; use RECOVER, no second run')
    run.mkdir(parents=True,exist_ok=False);cache=root/'hf_cache'
    os.environ.update(HF_HOME=str(cache),HF_HUB_CACHE=str(cache/'hub'),HF_DATASETS_CACHE=str(cache/'datasets'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    report=dict(schema='ni-4d-universe/sovereign-publication/v1.3',build=BUILD,request_id=request_id,execution='MODAL_SOVEREIGN_PUBLICATION_V1_3_GPU',app=APP_NAME,volume=VOL_NAME,recovery=False,scientific_pass=False,epistemic_scope=SCOPE,timeout_seconds=480,full_model_training_steps=0)
    def checkpoint(stage):
        report.update(stage=stage,elapsed_seconds=time.monotonic()-start);atomic_json(run/'progress.json',safe(report));volume.commit();print(stage,flush=True)
    status='FAILED'
    try:
        checkpoint('started')
        if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name(0):raise RuntimeError('A100 required, no fallback')
        if not cache.is_dir():raise RuntimeError('existing HF cache required')
        experiment(state,cache,report,checkpoint,run_dir=run);status='COMPLETED'
    except Exception as e:
        print(traceback.format_exc(),flush=True);report.update(error=type(e).__name__+': '+str(e)[:1000],scientific_pass=False)
    try:
        report['source_sha256_after']=source_hashes();report['sealed_state_rehash_verified']=state.stat().st_size==SEALED_BYTES and digest(state)==SEALED_SHA;report['source_rehash_verified']=report['source_sha256_after']==report.get('source_sha256_before')
    except Exception as e:report.update(sealed_state_rehash_verified=False,source_rehash_verified=False,rehash_error=str(e)[:300])
    if not (report['sealed_state_rehash_verified'] and report['source_rehash_verified']):status='FAILED';report['scientific_pass']=False
    report.update(status=status,gpu=str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None,torch_version=str(torch.__version__),elapsed_seconds=time.monotonic()-start)
    if status=='COMPLETED':checkpoint('completed')
    atomic_json(run/RECEIPT,safe(report));volume.commit();return safe(report)
