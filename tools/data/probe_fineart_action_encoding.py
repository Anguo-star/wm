from pathlib import Path
import argparse,hashlib,json,os
import numpy as np
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
from transformers import AutoTokenizer
root=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description='Read-only token/error probe of the one H=6 review trial; not a training codec.')
p.add_argument('--pilot',type=Path,required=True);p.add_argument('--trial',type=Path,required=True)
p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
args=p.parse_args();pilot=args.pilot;trial=args.trial
s=json.loads((pilot/'representative_sample.json').read_text());record=json.loads((trial/'trial.jsonl').read_text());answer=record['messages'][-1]['content']
tok=AutoTokenizer.from_pretrained(str(args.tokenizer),local_files_only=True)
def encode(v):
 if isinstance(v,dict):return '{'+','.join(json.dumps(k)+':'+encode(x) for k,x in v.items())+'}'
 if isinstance(v,list):return '['+','.join(encode(x) for x in v)+']'
 if isinstance(v,float):return f'{v+0.0:.6f}'.rstrip('0').rstrip('.') or '0'
 return json.dumps(v,ensure_ascii=False)
def nt(x):return len(tok.encode(x,add_special_tokens=False))
original=json.loads(answer);assert len(original['action']['deltas'])==6
compact=encode(original);assert json.loads(compact)==original
q=np.array(s['observation_state']);a=np.array(s['action_target']['values'][:6]);joints=[i for i in range(14) if i not in (6,13)]
variants=[{'name':'v0_fixed6','tokens':nt(answer),'additional_numeric_loss':False},
 {'name':'v0_compact_spelling_candidate','tokens':nt(compact),'additional_numeric_loss':False,'note':'same parsed numeric values as v0; requires a separately versioned serializer/parser'}]
for knots in [[6],[3,6],[2,4,6]]:
 # Uniform knots are a diagnostic, not semantic segmentation or a deployment choice.
 last=np.zeros(14);start=0;segments=[];reconstructed=[]
 for end in knots:
  off=np.round(a[end-1]-q,6);delta=np.round(off-last,6)
  segments.append({'ticks':end-start,'delta':delta.tolist()})
  for tick in range(1,end-start+1):reconstructed.append(q+last+delta*tick/(end-start))
  last=last+delta;start=end
 obj={'progress':original['progress'],'action':{'type':'joint_linear_segments_candidate','segments':segments}}
 err=np.abs(np.asarray(reconstructed)-a)
 variants.append({'name':'uniform_joint_linear_'+str(len(knots)),'tokens':nt(encode(obj)),
  'knots':knots,'max_joint_error_deg':float(np.rad2deg(err[:,joints].max())),
  'max_carriage_error_mm':float(err[:,[6,13]].max()*1000),'additional_numeric_loss':True,
  'not_validated':['semantic boundaries','EEF path','IK and collisions','task success','actual inference latency']})
report={'status':'diagnostic_only_not_a_final_codec','sample_id':s['sample_id'],'horizon_steps':6,'fps':30,
 'tokenizer':'local Qwen3.5-0.8B; not measured 9B decoding latency','variants':variants,
 'decision':'retain v0; primary method-reproduction direction is nanoAstra EEF semantics; joint compression is an ablation',
 'gripper_indices_basis':'official FineART joint_mapping.json: only indices 6 and 13 are prismatic carriage displacement'}
report['source_trial_sha256']=hashlib.sha256((trial/'trial.jsonl').read_bytes()).hexdigest()
report['tokenizer_path']=str(args.tokenizer.resolve())
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False))
