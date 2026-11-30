#!/usr/bin/env python3
"""Check one trial with the local Swift Qwen3.5 processor; never load model weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re


def read_commit(checkout):
    # Read local provenance without changing Git trust configuration.
    gitdir = checkout / '.git'
    if gitdir.is_file():
        gitdir = (checkout / gitdir.read_text().strip().removeprefix('gitdir: ')).resolve()
    head = (gitdir / 'HEAD').read_text().strip()
    if head.startswith('ref: '):
        ref = head[5:]
        loose = gitdir / ref
        if loose.is_file():
            head = loose.read_text().strip()
        else:
            head = next(line.split()[0] for line in (gitdir / 'packed-refs').read_text().splitlines()
                        if line.endswith(' ' + ref))
    if not re.fullmatch('[0-9a-f]{40,64}', head):
        raise ValueError('Unrecognized local Swift commit metadata')
    return head


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trial',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--max-length',type=int,default=4096)
    a=p.parse_args()
    if not (a.model/'config.json').is_file():
        raise ValueError('A local model/processor directory is required')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',IMAGE_MAX_TOKEN_NUM='512')
    os.environ.setdefault('OMP_NUM_THREADS','4')
    import swift
    import transformers
    from swift.model import get_model_processor
    from swift.template import get_template
    record=json.loads(a.trial.read_text())
    answer=record['messages'][-1]['content']
    if '<think>' in answer or '</think>' in answer:
        raise ValueError('Do not handwrite template framing in the JSON target')
    _,processor=get_model_processor(str(a.model.resolve()),load_model=False,download_model=False,model_type='qwen3_5')
    tok=processor.tokenizer
    template=get_template(processor,template_type='qwen3_5',max_length=a.max_length,
        truncation_strategy='raise',add_non_thinking_prefix=True,enable_thinking=False)
    template.set_mode('train');training=template.encode(record)
    ids,labels=training['input_ids'],training['labels']
    start=next(i for i,value in enumerate(labels) if value!=-100)
    if any(value!=-100 for value in labels[:start]) or labels[start:]!=ids[start:]:
        raise ValueError('Expected only the final assistant turn to be supervised')
    supervised=tok.decode(labels[start:])
    prefix='<think>\n\n</think>\n\n'
    if supervised!=prefix+answer+'<|im_end|>\n':
        raise ValueError('Unexpected assistant framing or supervised payload')
    rendered=tok.decode(ids)
    if rendered.count('<think>')!=1 or rendered.count('</think>')!=1:
        raise ValueError('Thinking prefix missing or duplicated')
    template.set_mode('transformers')
    inference=template.encode({'messages':record['messages'][:-1],'images':record['images']})
    inference_text=tok.decode(inference['input_ids'])
    if not inference_text.endswith('<|im_start|>assistant\n'+prefix):
        raise ValueError('Inference does not end in the matching empty-think framing')
    if ids[:len(inference['input_ids'])]!=inference['input_ids']:
        raise ValueError('Training and inference prompt token prefixes differ')
    if len(training['image_grid_thw'])!=4 or len(record['images'])!=4:
        raise ValueError('Expected exactly four current images')
    # Check the existing launcher's default enable_thinking=True training path too.
    default=get_template(processor,template_type='qwen3_5',max_length=a.max_length,
        truncation_strategy='raise',add_non_thinking_prefix=True)
    default.set_mode('train');default_encoding=default.encode(record)
    if default_encoding['input_ids']!=ids or default_encoding['labels']!=labels:
        raise ValueError('Existing launcher framing differs from explicit non-thinking training')
    report={'status':'passed','trial_sha256':hashlib.sha256(a.trial.read_bytes()).hexdigest(),
        'model_processor':str(a.model.resolve()),'loaded_model_weights':False,
        'scope':'Qwen3.5 local processor/template check; rerun with the exact 9B processor before 9B training',
        'swift_version':swift.__version__,'transformers_version':transformers.__version__,
        'swift_commit':read_commit(Path(swift.__file__).resolve().parents[1]),
        'max_length':a.max_length,'truncation_strategy':'raise','total_tokens':len(ids),
        'image_tokens':ids.count(248056),'image_grid_thw':training['image_grid_thw'].tolist(),
        'assistant_json_tokens':len(tok.encode(answer,add_special_tokens=False)),
        'supervised_tokens':len(ids)-start,'masked_context_tokens':start,
        'loss_mask':'system, user, images and history masked; final empty-think framing, JSON and turn ending supervised',
        'empty_think_blocks':1,'training_inference_prefix_match':True,'existing_launcher_training_match':True,
        'inference_enable_thinking':False,'actual_model_latency_measured':False}
    out=a.trial.parent
    (out/'template_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (out/'supervised_text.txt').write_text(supervised)
    (out/'rendered_training.txt').write_text(rendered)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
