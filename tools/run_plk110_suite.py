#!/usr/bin/env python3
"""Reproducible guarded suites; execute only inside the isolated flint-1063 root."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

ROOT=Path('/home/yuanyiyan/heteroloop_v1_build')
GUARD=Path(__file__).with_name('plk110_bringup.py')
FLAGS={'--ablation','--experiment','--config','--fixed-output-depth','--tool-window-ms',
       '--max-new-tokens','--tool-result-file','--warmup-tokens','--measure-tokens','--baseline-order','--dataset-file','--max-examples','--accuracy-kind','--token-exit-config','--e1-recovery-lane'}
MODES={'unit','e1_equiv','e52_toolwait','e6_matrix','generate','baseline','weight_audit','accuracy'}

def validate_manifest(value):
    if set(value)!={'schema_version','capacity','prompt_file','stages'} or value['schema_version']!=1 or value['capacity']!=512:
        raise ValueError('Suite schema/capacity must be v1 / 512')
    if not re.fullmatch(r'prompts/[A-Za-z0-9_-]+\.txt',value['prompt_file']):raise ValueError('Unsafe prompt path')
    if not isinstance(value['stages'],list) or not value['stages']:raise ValueError('Empty suite')
    names=set()
    for stage in value['stages']:
        if set(stage)!={'name','mode','extra'} or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,39}',stage['name']) or stage['name'] in names:
            raise ValueError('Invalid/duplicate stage')
        names.add(stage['name'])
        if stage['mode'] not in MODES or not isinstance(stage['extra'],list) or len(stage['extra'])%2:raise ValueError('Invalid mode/options')
        flags=set()
        for flag,arg in zip(stage['extra'][::2],stage['extra'][1::2]):
            if flag not in FLAGS or flag in flags or not isinstance(arg,str):raise ValueError('Invalid/duplicate override')
            flags.add(flag)
            if flag=='--config' and not re.fullmatch(r'configs/[A-Za-z0-9_-]+\.json',arg):raise ValueError('Unsafe config path')
            if flag=='--tool-result-file' and not re.fullmatch(r'prompts/[A-Za-z0-9_-]+\.txt',arg):raise ValueError('Unsafe tool path')
            if flag=='--dataset-file' and not re.fullmatch(r'prompts/[A-Za-z0-9_-]+\.jsonl',arg):raise ValueError('Unsafe dataset path')
            if flag=='--token-exit-config' and not re.fullmatch(r'experiments/token_exit/[A-Za-z0-9_-]+\.json',arg):raise ValueError('Unsafe token exit policy path')
    return value

def check_events(events,mode):
    if not events or not any(r.get('event')=='device_run' and r.get('simulation') is False for r in events):raise ValueError('Not a real device run')
    admission=[r for r in events if r['event']=='device_admission']
    if mode!='weight_audit' and not admission:raise ValueError('No unified device-admission evidence')
    for row in admission:
        for field,limit in [('battery',40.5),('skin',43),('max_nsp',60)]:
            if row.get(field) is not None and row[field]>limit:raise ValueError('Thermal limit crossed: '+field)
        if row['allowed'] and (row['thermal_status'] not in (0,1) or row['mem_available']<1536*1024*1024):raise ValueError('Unsafe admission')
        if row['allowed'] and any(row.get(field) is None or not math.isfinite(row[field]) or row[field]<0 for field in ('battery','skin','max_nsp')):
            raise ValueError('Incomplete allowed measurement')
        if row['allowed'] and (not math.isfinite(row['sample_ms']) or row['sample_ms']<=row['after_ms']):raise ValueError('Stale allowed measurement')
    if mode=='e1_equiv':
        rows=[r for r in events if r['event']=='e1_equivalence']
        if len(rows)!=3 or not all(r['fp16_bitwise_equal'] for r in rows):raise ValueError('E1 mismatch')
    elif mode=='baseline':
        rows=[r for r in events if r['event']=='baseline_summary']
        comparison=[r for r in events if r['event']=='baseline_comparison']
        if len(rows)!=2 or len(comparison)!=1 or not comparison[0]['sampled_ids_equal']:raise ValueError('Baseline mismatch')
        if any(r['graph_ms']<=0 or r['measured_tokens']<=0 for r in rows):raise ValueError('Invalid baseline timing')
    elif mode=='accuracy':
        rows=[r for r in events if r['event']=='accuracy_summary']
        if len(rows)!=1 or rows[0]['scored_tokens']<=0 or not rows[0]['teacher_forced']:raise ValueError('No real accuracy scores')
    elif mode=='generate':
        if not any(r['event']=='generation_summary' and r['generated_tokens']>0 and not r['fixed_history'] for r in events):raise ValueError('No generation')
    elif mode not in ('weight_audit',):
        rows=[r for r in events if r['event']=='device_summary']
        if len(rows)!=(6 if mode=='e6_matrix' else 1) or not all(r['strict_pass'] for r in rows):raise ValueError('Strict did not pass every arm')

def main():
    import fcntl
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--label',required=True)
    parser.add_argument('--stage',action='store_true')
    parser.add_argument('--retain-package',action='store_true')
    args=parser.parse_args()
    if socket.gethostname()!='flint-1063' or Path.cwd().resolve()!=ROOT:raise RuntimeError('Wrong host/root')
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,39}',args.label):raise ValueError('Unsafe label')
    manifest=Path(args.manifest).resolve()
    if not manifest.is_relative_to(ROOT/'experiments'):raise ValueError('Manifest must be under experiments/')
    suite=validate_manifest(json.loads(manifest.read_text()))
    directory=ROOT/'results'/args.label
    if directory.exists():raise FileExistsError('Never overwrite suite evidence: '+str(directory))
    with (ROOT/'suite-controller-15002.lock').open('a+') as controller:
        fcntl.flock(controller,fcntl.LOCK_EX|fcntl.LOCK_NB)
        directory.mkdir()
        result={'manifest':str(manifest.relative_to(ROOT)),'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'runs':[],'status':'running'}
        def guarded(action,label,extra=()):
            log=directory/(label+'.guard.log')
            command=[sys.executable,'-u',str(GUARD),action,'--label',label,*extra]
            with log.open('w') as output:p=subprocess.run(command,stdout=output,stderr=subprocess.STDOUT)
            if p.returncode:raise RuntimeError('Guard failed: '+str(log))
        def cool(stage):
            for attempt in range(40):
                label=args.label+'-pre-'+stage+'-'+str(attempt)
                guarded('probe',label)
                snapshot=json.loads((ROOT/'results'/label/'end.json').read_text())
                ready=(snapshot['thermal_status'] in (0,1) and snapshot['battery'] is not None and snapshot['battery']<=39 and
                       snapshot['skin'] is not None and snapshot['skin']<=40 and snapshot['max_nsp'] is not None and snapshot['max_nsp']<=38 and
                       snapshot['mem_available_kib'] is not None and snapshot['mem_available_kib']>=1536*1024)
                print('READY' if ready else 'COOLING',stage,json.dumps(snapshot),flush=True)
                if ready:return
                time.sleep(15)
            raise RuntimeError('Cooldown timeout')
        try:
            if args.stage:guarded('stage',args.label+'-stage')
            guarded('inventory',args.label+'-pre-inventory')
            for stage in suite['stages']:
                cool(stage['name']);label=args.label+'-'+stage['name']
                print('RUN',label,flush=True)
                guarded('run',label,['--mode',stage['mode'],'--prompt-file',suite['prompt_file'],'--extra',*stage['extra']])
                events=[json.loads(line) for line in (ROOT/'results'/label/'events.jsonl').read_text().splitlines() if line.strip()]
                check_events(events,stage['mode'])
                result['runs'].append({'label':label,'mode':stage['mode'],'extra':stage['extra'],
                    'exit':json.loads((ROOT/'results'/label/'exit.json').read_text()),
                    'summaries':[r for r in events if r['event'] in ('baseline_summary','baseline_comparison','device_summary','generation_summary','tool_wait','e1_equivalence')]})
                (directory/'suite.json').write_text(json.dumps(result,indent=2))
                print('PASS',label,flush=True)
            cool('inventory');guarded('inventory',args.label+'-inventory');result['status']='pass'
        except BaseException as error:
            result['status']='failed';result['error']=str(error);raise
        finally:
            if not args.retain_package:
                try:guarded('cleanup',args.label+'-cleanup');result['cleanup']='REMOVED'
                except Exception as error:result['cleanup_error']=str(error);result['status']='failed'
            (directory/'suite.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
        if result['status']!='pass':raise RuntimeError('Suite cleanup/verification failed')

if __name__=='__main__':main()
