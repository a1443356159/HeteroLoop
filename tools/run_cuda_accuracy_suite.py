#!/usr/bin/env python3
"""Guarded CUDA validation on the authorized, isolated flint-1058 GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import statistics
import socket
import subprocess
import time

ROOT=Path('/home/yuanyiyan/heteroloop_cuda_accuracy')
GPU='GPU-5230ed6b-99d1-5f7f-b746-707c95ab50ce'
MODEL_SHA='00eecef2dab71d8363fd627bd56dd34d61142eab94f233b45e5a054a2b52ed3a'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def gpu_state():
    fields='uuid,name,driver_version,temperature.gpu,memory.used,memory.total,utilization.gpu'
    raw=subprocess.check_output(['nvidia-smi','--id='+GPU,'--query-gpu='+fields,'--format=csv,noheader,nounits'],text=True,timeout=15).strip()
    uuid,name,driver,temp,used,total,util=[s.strip() for s in raw.split(',')]
    if uuid!=GPU or '4090' not in name:raise RuntimeError('Unexpected CUDA target')
    return dict(uuid=uuid,name=name,driver=driver,temperature_c=float(temp),used_mib=int(used),total_mib=int(total),utilization=int(util),timestamp=time.time())

def verify_decode_profile(rows):
    def get(k):return [x for x in rows if x['event']==k]
    cfg,=get('decode_profile')
    arm=cfg['arm']
    dynamic=arm in ('reuse','quiet','guard2','generic','direct','resident')
    ids=[x['id']for x in get('decode_history')]
    samples=get('decode_sample')
    if (len(ids)!=cfg['examples'] or not ids or len(set(ids))!=len(ids) or
            any(x['inputs'][1:]!=x['targets'][:-1] or len(x['targets'])!=64 for x in get('decode_history'))):
        raise RuntimeError('Invalid fixed histories')
    if [(x['trial'],x['id'],x['index'])for x in samples]!=[(t,j,i)for t in range(4)for j in ids for i in range(64)]:
        raise RuntimeError('Missing single-token decode samples')
    if any(x['arm']!=arm or x['wall_ms']<=0 or x['depth'] not in (2,3,4) or
           x['confidence_ms']>x['features_ms'] or x['backend_ms']>x['wall_ms'] or
           (arm!='native' and (x['graph_ms']<=0 or x['graph_ms']>x['backend_ms'] or
                x['graphs']!=(x['depth']-1 if dynamic else 1)))
           for x in samples):
        raise RuntimeError('Invalid clock or graph count')
    if (arm in ('guard2','fixed2') and any(x['depth']!=2 for x in samples)) or (
            arm in ('full','staged4','native') and any(x['depth']!=4 for x in samples)):
        raise RuntimeError('Incorrect forced depth')
    expected=[(s['trial'],s['id'])for s in get('decode_span')]
    if expected!=[(t,j) for t in range(4) for j in ids]:
        raise RuntimeError('Missing outer timing spans')
    for i,x in enumerate(get('decode_span')):
        chunk=samples[64*i:64*(i+1)]
        if x['wall_ms']<sum(y['wall_ms']for y in chunk)-.001:
            raise RuntimeError('Outer clock shorter than step sum')
    if arm!='native':
        # Both contexts may be initialized. Only foreground submissions are
        # permitted in this no-recovery profile.
        backend,=(x for x in get('cuda_backend') if x['role']=='foreground')
        if 'native_tail_available' in backend:
            if (len(get('cuda_admission'))!=sum(s['graphs'] for s in samples)+4*len(ids) or
                    any(x['role']!='foreground' for x in get('cuda_admission'))):
                raise RuntimeError('Unexpected decode admission count or role')
            if dynamic:
                flags=(backend['direct_vram_probe'],backend['native_tail_available'],backend['device_confidence'])
                expected=(arm!='generic',arm not in ('generic','direct'),arm not in ('generic','direct','resident'))
                if flags!=expected or any(s['gpu_confidence']!=(s['graphs'] if flags[2] else 0) for s in samples):
                    raise RuntimeError('CUDA decode control mismatch')
                if flags[1] and any(s['kv_bytes'] or s['import_bytes'] for s in samples):
                    raise RuntimeError('Adaptive KV left the device')
                if flags[1] and arm!='quiet':
                    work,=get('kv_work')
                    if (work['native_decode_tokens']!=len(samples) or work['exported_tokens'] or
                            work['resident_misses'] or work['host_kv_payload_bytes']):
                        raise RuntimeError('Unplanned adaptive KV staging')
    if get('recovery_complete') or get('selected_pair') or get('consumer_guard'):
        raise RuntimeError('Unexpected repairs in decode profile')


def verify_events(rows,mode):
    if not any(r['event']=='device_run' and r['reference_domain']=='cuda' and not r['heterogeneous_hardware'] and r['simulation'] is False for r in rows):raise RuntimeError('Missing real CUDA identity')
    admission=[r for r in rows if r['event']=='cuda_admission']
    if not admission or not all(r['allowed'] for r in admission):raise RuntimeError('CUDA graph admission failed/missing')
    if mode=='accuracy' and any(r['event']=='decode_profile' for r in rows):
        verify_decode_profile(rows)
    elif mode in ('throughput','accuracy') and any(r['event']=='wide_depth' for r in rows):
        wide_summary(rows,mode=='throughput')
    elif mode=='e1_equiv':
        equivalent=[r for r in rows if r['event']=='e1_equivalence']
        if len(equivalent)!=3 or not all(r['fp16_bitwise_equal'] and r['probe_checked'] and r['fp32_logits_bitwise_equal'] for r in equivalent):raise RuntimeError('CUDA E1 KV/logits mismatch')
    elif mode=='accuracy' and any(r['event']=='invalidation_summary' for r in rows):
        studies=[r for r in rows if r['event']=='kv_invalidation']
        if len(studies)!=6 or len({r['id'] for r in studies})!=6:raise RuntimeError('Missing fixed-history controls')
        for study in studies:
            if not study['rebuilt_bitwise_equal'] or not study['stale_strict_rejected'] or study['probe_committed']:
                raise RuntimeError('Invalid stale probe or rebuilt prefix')
            depth=study['source_depth']
            if study['invalidated_computed']!=study['suffix_tokens']*(4-depth):
                raise RuntimeError('Unexpected invalidation boundary')
            if any(q['changed_words'] for q in study['suffix_by_round'] if q['round']<=depth):
                raise RuntimeError('A later round changed an earlier round')
    elif mode=='accuracy':
        summaries=[r for r in rows if r['event']=='accuracy_summary']
        if len(summaries)!=1 or summaries[0]['scored_tokens']<=0:raise RuntimeError('No accuracy scores')
    elif mode=='baseline':
        summaries=[r for r in rows if r['event']=='baseline_comparison']
        if len(summaries)!=1 or not summaries[0]['sampled_ids_equal']:raise RuntimeError('Baseline output mismatch')
    elif mode=='throughput' and any(r['event']=='live_recovery' for r in rows):
        live_summary(rows)
    elif mode=='throughput' and any(r['event']=='loop_trial' for r in rows):
        loop_summary(rows)
    elif mode=='throughput':
        phases=[r for r in rows if r['event']=='throughput_phase']
        native=[r for r in rows if r['event']=='native_context']
        if not phases:raise RuntimeError('Missing timed phases')
        path=phases[0]['path']
        if (path in ('native','serial','continuous'))!=bool(native):raise RuntimeError('Wrong runtime path')
        counts={'mixed':272} if path in ('serial','continuous') else {'prefill':128,'decode':32}
        if [(p['trial'],p['phase']) for p in phases]!=[(i,s) for i in range(4) for s in counts]:
            raise RuntimeError('Missing throughput samples')
        for p in phases:
            if p['tokens']!=counts[p['phase']] or p['warmup']!=(p['trial']==0) or p['wall_ms']<=0 or not p['top1']:
                raise RuntimeError('Invalid timing or token count')
            if p['phase']=='mixed':
                if p['requests']!=4 or p['prefilled']!=208 or p['decoded']!=64 or len(p['top1'])!=68:raise RuntimeError('Sequence accounting')
                if path=='continuous' and not (p['refills'] and p['mixed_steps'] and p['multi_sequence_steps']):raise RuntimeError('Missing live refill')
                if path=='serial' and (p['refills'] or p['mixed_steps'] or p['multi_sequence_steps']):raise RuntimeError('Serial isolation')
            elif len(p['top1'])!=p['logical_batches']:raise RuntimeError('Missing output row')
            if path=='runtime' and p['foreground_rounds']!=4*p['tokens']:raise RuntimeError('Unexpected B0 depth')
    elif mode=='agent':
        turns=[r for r in rows if r['event']=='agent_turn']
        math=[r for r in rows if r['event']=='agent_math']
        answers=[r for r in rows if r['event']=='agent_answer']
        tools=[r for r in rows if r['event']=='agent_tool']
        requests=[r for r in rows if r['event']=='agent_request']
        count=2*max(1,sum(r['event']=='agent_trial' for r in rows))
        if len(turns)!=count or len(answers)!=count or len(requests)!=count:raise RuntimeError('Incomplete agent turns')
        ids=[]
        for i,(t,q,a) in enumerate(zip(turns,requests,answers),1):
            if not q['min_calls']<=t['calls']<=q['max_calls'] or a['calls']!=t['calls']:raise RuntimeError('Agent call budget')
            ids.extend(f'{i}-{k+1}' for k in range(t['calls']))
        if [r['call_id'] for r in math]!=ids or [r['call_id'] for r in tools]!=ids:
            raise RuntimeError('Missing or repeated tool invocation')
        for r in math:
            a,b=r['arguments']['a'],r['arguments']['b']
            if r['name'] not in ('add','mul') or r['value']!=(a+b if r['name']=='add' else a*b):raise RuntimeError('Invalid tool calculation')
        samples=[r for r in rows if r['event']=='agent_sample']
        if not samples or any(r['depth']!=4 for r in samples if r['protected']):raise RuntimeError('Unprotected argument')
        for r in samples:
            if r['action']<turns[r['turn']-1]['calls'] and not r['protected']:raise RuntimeError('Tool field bypassed guard')
        if sum(r['generated'] for r in turns)!=len(samples) or any(bool(r['result_tokens'])!=bool(r['calls']) for r in turns):raise RuntimeError('Agent accounting')
        prefills=[r for r in rows if r['event']=='agent_prefill' and r['result']]
        if len(prefills)!=len(tools) or any(p['evaluated']!=t['result_tokens'] for p,t in zip(prefills,tools) if not t['history_rebuilt']):
            raise RuntimeError('Unexpected result prefill')
        summaries=[r for r in rows if r['event']=='agent_summary']
        if len(summaries)!=1:raise RuntimeError('Agent did not close')
        seen=set()
        for result,tool in zip(math,tools):
            key=tool['turn'],result['name'],tuple(sorted(result['arguments'].items()))
            if tool['cache_hit']!=(key in seen and requests[tool['turn']-1]['tool_cache']):raise RuntimeError('Tool cache mismatch')
            if tool['cache_hit'] and tool['wait_ms']!=0:raise RuntimeError('Synthetic wait for cached result')
            seen.add(key)
        hits=sum(t['cache_hit'] for t in tools)
        if summaries[0]['executions']!=len(ids)-hits or sum(t['tool_cache_hits'] for t in turns)!=hits:raise RuntimeError('Tool execution count')
    elif mode=='generate':
        if not any(r['event']=='generation_summary' and r['generated_tokens']>0 for r in rows):raise RuntimeError('No generated tokens')
    elif mode=='e6_matrix':
        arms=[r['ablation'] for r in rows if r['event']=='matrix_arm']
        summaries=[r for r in rows if r['event']=='device_summary']
        if arms!=list(range(6)) or len(summaries)!=6 or not all(r['strict_pass'] for r in summaries):raise RuntimeError('Incomplete/failed six-arm matrix')
    elif not any(r['event']=='device_summary' and r['strict_pass'] for r in rows):raise RuntimeError('Strict did not pass')

def consumer_summary(rows,mode,name):
    """Validate real consumer paths and reconstruct each turn's reservations."""
    def events(kind):
        return [r for r in rows if r['event']==kind]
    config,=events('consumer_config')
    turns=[]
    pending=None
    for r in rows:
        if r['event']=='consumer_turn':
            if pending or (r['rounds'],r['service_ms'])!=(config['max_optional_rounds'],config['max_optional_ms']):
                raise RuntimeError('Consumer turn started with stale reservations')
            turns.append(dict(turn=r['turn'],reserved=0,remaining_ms=r['service_ms']))
        elif r['event']=='consumer_reserve':
            t=turns[-1]
            t['reserved']+=r['rounds']
            t['remaining_ms']-=r['predicted_ms']
            if (pending or r['rounds']<=0 or config['max_optional_rounds']-t['reserved']!=r['rounds_left']
                    or r['rounds_left']<0 or r['ms_left']<0 or abs(t['remaining_ms']-r['ms_left'])>1e-5):
                raise RuntimeError('Consumer admission exceeded shared turn budget')
            pending=r
        elif r['event']=='consumer_settle':
            if not pending or r['predicted_ms']!=pending['predicted_ms'] or r['backend_ms']<0:
                raise RuntimeError('Unmatched consumer completion')
            t=turns[-1]
            t['remaining_ms']=max(0,t['remaining_ms']-max(0,r['backend_ms']-pending['predicted_ms']))
            if abs(t['remaining_ms']-r['ms_left'])>1e-5 or pending['rounds_left']!=r['rounds_left']:
                raise RuntimeError('Consumer settlement mismatch')
            pending=None
    work,=[r for r in events('kv_work') if r['consumer_enabled']]
    if pending or not turns or work['optional_reserved_rounds']!=sum(t['reserved'] for t in turns):
        raise RuntimeError('Incomplete turn accounting')
    if work['total_rounds']!=sum(work[k] for k in ('foreground_rounds','catchup_rounds','background_primary_rounds','background_secondary_rounds')):
        raise RuntimeError('Total recovery work mismatch')
    readers=events('kv_consumer')
    if not readers or any(not r['strict'] for r in readers):
        raise RuntimeError('Uncalibrated mixed read or missing consumer')
    info=dict(turns=turns,reads=len(readers),chunks=len(events('chunk_plan')),
              guard_restores=len(events('consumer_guard')),work=work,policy=config)
    if name in ('consumer-full','consumer-selected','consumer-window','consumer-no-time','consumer-partial'):
        plans=events('consumer_plan')
        batches=[r for r in events('recovery_dispatch') if r['source']=='consumer']
        repair,=events('accuracy_repair_kv')
        n=repair['prefix_tokens']
        expected={'consumer-full':[(0,4),(1,4)],'consumer-selected':[(n-1,4)],'consumer-partial':[(n-1,3)],
                  'consumer-window':[(n-3,3),(n-2,4),(n-1,4)],'consumer-no-time':[]}[name]
        if (not plans or any(r['stage']!=2 or r['dependency']!=config['dependency'] for r in plans) or
                [(r['begin'],r['target_depth']) for r in batches]!=expected or
                any(r['lane']!='secondary' or r['end']!=r['begin']+1 for r in batches)):
            raise RuntimeError('Unexpected consumer dispatch')
        planned={'full':2*n,'selected':config['max_target_depth']-2,'window':5}[config['dependency']]
        rounds=sum(d-2 for _,d in expected)
        strict=2*n-(rounds if config['dependency']=='full' else 0)
        if (plans[0]['full_missing']!=(config['max_target_depth']-2)*n or plans[0]['closure_missing']!=planned or
                work['optional_reserved_rounds']!=rounds or work['strict_repair_rounds']!=strict or
                work['background_secondary_rounds']!=rounds or work['catchup_rounds']!=strict or
                work['discarded_repair_rounds'] or work['fixed_replay_rounds'] or
                work['truncated_rounds']!=(rounds if config['dependency']!='full' else 0)):
            raise RuntimeError('Unexpected recovery work')
        if name in ('consumer-full','consumer-no-time') and work['budget_holds']!=1:
            raise RuntimeError('Expected exactly one budget stop before Strict')
        if not (repair['fp16_bitwise_equal'] and repair['fp16_words']==n*4*24*4096 and
                repair['fp32_logits_bitwise_equal'] and repair['probe_logits']==49152):
            raise RuntimeError('Strict read differs from Full R4')
        info.update(first_plan=plans[0],dispatch=expected,strict_check=repair)
    if name=='consumer-guard':
        commits=events('token_output_commit')
        if (not any(r['continuation'] and r['strict'] for r in events('consumer_guard')) or
                not work['history_resumes'] or work['history_pauses']!=work['history_resumes'] or
                work['discarded_foreground_rounds'] or not commits or
                len({r['position'] for r in commits})!=len(commits)):
            raise RuntimeError('Guard failed to resume the same token')
    if mode in ('generate','agent'):
        if not info['chunks'] or any(r['optional_rounds_left'] is None for r in events('chunk_plan')):
            raise RuntimeError('Missing budget-aware joint chunks')
        if not any(r['source']=='token_guard' for r in readers):
            raise RuntimeError('Missing token guard reads')
    if mode=='agent':
        if (len(turns)!=2 or not any(r['source']=='protected' for r in readers)
                or not all(r['native_append'] for r in events('prefill_batch'))):
            raise RuntimeError('Missing protected Agent or native prefill')
        info.update(protected_samples=sum(r['protected'] for r in events('agent_sample')),
                    result_prefills=sum(r['result'] for r in events('agent_prefill')))
    return info


def agent_pack_summary(rows,name,controls,repeats):
    prompt,arm=name.split('-',1)
    events=lambda key:[r for r in rows if r['event']==key]
    starts=events('agent_trial')
    ends=events('agent_trial_end')
    work,=events('kv_work')
    if (len(starts)!=repeats+1 or len(ends)!=len(starts) or
            any(not e['native_append'] for e in events('prefill_batch')) or
            work['discarded_foreground_rounds'] or work['discarded_repair_rounds'] or
            work['history_pauses']!=work['history_resumes']):
        raise RuntimeError('Invalid Agent repeats, native prefill or recovery accounting')
    metrics=[]
    for i,(start,end) in enumerate(zip(starts,ends)):
        if (start['trial']!=i or end['trial']!=i or start['warmup']!=(i==0) or
                not start['dedicated_cuda'] or end['wall_ms']<=0):
            raise RuntimeError('Invalid Agent trial boundary')
        group=[r for r in rows if start['event_seq']<r['event_seq']<end['event_seq']]
        get=lambda key:[r for r in group if r['event']==key]
        first,last=get('agent_turn')
        samples=get('agent_sample')
        tools=[(r['name'],r['arguments'],r['value']) for r in get('agent_math')]
        answers=[r['answer'] for r in get('agent_answer')]
        calls=[r['selected_id'] for r in samples]
        depths=[r['depth'] for r in samples]
        decisions=get('token_exit_decision')
        exits=[(r['position'],r['round_begin'],r['depth'],r['exit'],r['reason']) for r in decisions]
        commits=get('token_output_commit')
        if (len(tools)!=3 or len(answers)!=2 or first['calls']!=2 or last['calls']!=1 or
                len(samples)!=first['generated']+last['generated'] or
                len(get('agent_prefill'))!=5 or get('agent_prefill')[0]['reused'] or
                any(r['output_committed'] or r['reason']=='history_not_ready_or_changed' for r in decisions) or
                len(set(r['position'] for r in commits))!=len(commits) or
                len(commits)!=sum(r['exit'] for r in decisions) or
                (arm!='r4' and not decisions)):
            raise RuntimeError('Invalid Agent trajectory or duplicated foreground token')
        series=(tools,answers,calls,depths,exits)
        if controls.setdefault(name,series)!=series:raise RuntimeError('Non-repeatable Agent trajectory')
        pairs=get('lookahead_pair')
        align=get('lookahead_align')
        widths=[sum(r['rows']==w for r in pairs) for w in (1,2,3)]
        cap={'one':1,'two':2,'three':3,'joint':2}.get(arm,0)
        if (any(not r['exact'] or not 1<=r['rows']<=cap or
                r['recovered']+r['rows']-1>r['target'] or r['target']>=r['current'] for r in pairs+align) or
                sum(widths)!=len(pairs) or sum(r['rows']*2 for r in pairs)+sum(r['rows'] for r in align)>64):
            raise RuntimeError('Invalid joint repair or optional budget')
        if prompt in ('explain','formula') and arm in ('one','two','three'):
            if not widths[cap-1] or not any(r['round_begin'] for r in decisions):
                raise RuntimeError('Missing dynamic continuation or requested packing width')
            if prompt=='explain' and not align:raise RuntimeError('R3 frontier not advanced')
        if arm.startswith('joint') and not get('chunk_plan'):raise RuntimeError('Joint router not exercised')
        handoff=get('agent_handoff')
        if arm!='replay':
            h,=handoff
            if h['length']!=h['exact_prefix'] or get('agent_prefill')[3]['reused']!=h['length']:
                raise RuntimeError('Next turn did not consume the exact prefix')
        elif handoff:raise RuntimeError('Replay control performed handoff')
        metrics.append(dict(wall_ms=end['wall_ms'],generated=len(samples),free_tokens=first['free_tokens'],
            free_ms=first['free_ms'],handoff_ms=handoff[0]['elapsed_ms'] if handoff else 0,
            pending=handoff[0]['pending'] if handoff else None,protected=sum(r['protected'] for r in samples),
            prefilled=first['prefilled']+last['prefilled'],pair_widths=widths,aligned=sum(r['rows'] for r in align),
            continued=sum(r['round_begin']==2 for r in decisions),depths=[depths.count(d) for d in (2,3,4)],
            result_prefill_ms=sum(r['elapsed_ms'] for r in get('agent_prefill') if r['result']),
            wait_ms=sum(r['wait_ms'] for r in get('agent_tool')),tool_strict_ms=sum(r['strict_ms'] for r in get('agent_tool'))))
    if arm=='replay':return dict(measured=metrics[1:],answers=answers,tools=tools)
    probe,=events('agent_probe')
    logits=events('agent_logits')
    if (len(probe['kv_hashes'])!=probe['length']*4 or probe['logits']!=49152 or
            len(logits)!=len(samples) or any(r['values']!=49152 for r in logits)):
        raise RuntimeError('Incomplete Agent warmup fingerprints')
    identity=(series,[r['hash'] for r in logits],probe['kv_hashes'],probe['probe_hash'],probe['probe_token'])
    family='r4' if arm=='r4' else 'chunk' if arm.startswith('joint') else 'adaptive'
    if controls.setdefault((prompt,family),identity)!=identity:
        raise RuntimeError('Packing changed decisions, sampled logits, tools, KV or probe')
    return dict(measured=metrics[1:],answers=answers,tools=tools,kv_rows=len(probe['kv_hashes']),
                output_logit_vectors=len(logits),probe_logits=probe['logits'],family=family)


def partial_summary(rows,name,controls,repeats):
    prompt,arm,width=name.split('-')
    width=int(width)
    info=agent_pack_summary(rows,prompt+'-'+arm,controls,repeats)
    events=lambda key:[r for r in rows if r['event']==key]
    policy,=events('policy_config')
    if policy['strict_batch']!=width or policy['max_span_len']!=32:
        raise RuntimeError('Wrong strict width or span length')
    if arm!='replay':
        final,=events('agent_final_probe')
        if len(final['kv_hashes'])!=4*final['length'] or final['logits']!=49152:
            raise RuntimeError('Incomplete second-turn verification')
        metrics=['position','depth','round_begin','exit','reason','entropy','margin']
        identity=(final['kv_hashes'],final['probe_hash'],final['probe_token'],
                  [tuple(r[k] for k in metrics) for r in events('token_exit_decision')])
        if controls.setdefault((prompt,info['family'],'final'),identity)!=identity:
            raise RuntimeError('Changed final KV, logits, confidence or continuation')
        info['final_kv_rows']=len(final['kv_hashes'])
    for start,end,metrics in zip(events('agent_trial')[1:],events('agent_trial_end')[1:],info['measured']):
        trial=[r for r in rows if start['event_seq']<r['event_seq']<end['event_seq']]
        repairs=[r for r in trial if r['event']=='recovery_complete' and r.get('strict_catchup')]
        if any(r['fixed_token_replay'] or not r['native_exact'] or r['partial_prefill']!=(r['end']-r['begin']>1)
               or not 1<=r['end']-r['begin']<=width for r in repairs):
            raise RuntimeError('Invalid Strict graph or missing checkpoint')
        spans=[[r[k] for k in ('begin','end','round_begin','depth')] for r in repairs]
        work=[(p,d) for b,e,lo,hi in spans for p in range(b,e) for d in range(lo+1,hi+1)]
        if controls.setdefault((prompt,arm,'work'),work)!=work:
            raise RuntimeError('Strict work differs between scalar and batched runs')
        metrics.update(strict_spans=spans,strict_rounds=len(work),strict_ms=sum(r['wall_ms'] for r in repairs),
                       strict_graph_ms=sum(r['graph_ms'] for r in repairs))
        if prompt=='explain' and arm in ('two','demand'):
            times={r['position']:r['monotonic_ms'] for r in trial if r['event']=='agent_sample'}
            stall=[r for r in repairs if 345<=r['begin']<374 and r['depth']==3]
            if ([(p,r['round_begin']) for r in stall for p in range(r['begin'],r['end'])]!=[(p,2) for p in range(345,374)]
                    or len(stall)!=(29+width-1)//width):
                raise RuntimeError('Expected exact H2 to H3 catch-up at position 374')
            metrics.update(gap374_ms=times[375]-times[374],catchup374_ms=sum(r['wall_ms'] for r in stall))
    return info


def wide_summary(rows,timed):
    def events(event):return [r for r in rows if r['event']==event]
    expected={(p,b) for b in (0,1,2,3,4,7,8,15,16,31)
              for p in (('grouped',) if b<=3 else ('grouped','native'))}
    histories={x['id']:x for x in events('wide_history')}
    depth,=events('wide_depth')
    n=sum(len(x['inputs']) for x in histories.values())
    if (not histories or len(histories)!=depth['examples'] or len(histories)!=len(events('wide_history'))
            or n!=depth['r2_vs_r4']['scored_tokens']):
        raise RuntimeError('Incomplete teacher-forced data')
    report={}
    key=lambda x:(x['projection'],x['rows'])
    for scores in events('wide_scores'):
        p,b=key(scores)
        checks=[x for x in events('wide_check') if key(x)==(p,b)]
        if (not checks or {x['id'] for x in checks}!=set(histories) or len(checks)!=len(histories) or
                scores['vs_r2']['scored_tokens']!=n):
            raise RuntimeError('Missing numerical width checks')
        for x in checks:
            hist=histories[x['id']]
            size=len(hist['inputs'])
            count=(size-1)//b if b else 0
            if (not 32<=size<=64 or hist['targets'][:-1]!=hist['inputs'][1:] or
                    size!=len(x['top1']) or size!=len(hist['targets']) or x['pairs']!=count or
                    x['pending']!=size-b*count or x['kv_fp16']['values']!=size*4*24*4096 or
                    x['probe_fp32']['values']!=49152 or x['r2_logits']['values']!=size*49152 or
                    [i for i,(a,z) in enumerate(zip(hist['r2_top1'],x['top1'])) if a!=z]!=x['top1_changes'] or
                    (p=='grouped' and (not x['bitwise_equal'] or x['guard_changes'] or x['top1_changes']))):
                raise RuntimeError('Invalid history, accounting or grouped reference')
        record=dict(quality=scores['vs_r2'],changes=sum(len(x['top1_changes']) for x in checks),
                    guard_flips=sum(len(x['guard_changes']) for x in checks),
                    probe_matches=sum(x['probe_top1_equal'] for x in checks),examples=len(checks),
                    pairs=sum(x['pairs'] for x in checks),
                    changed_words=sum(x['kv_fp16']['changed'] for x in checks),
                    kv_words=sum(x['kv_fp16']['values'] for x in checks),
                    max_probe_error=max(x['probe_fp32']['max_abs'] for x in checks),
                    max_kv_error=max(x['kv_fp16']['max_abs'] for x in checks))
        if timed:
            trials=[r for r in events('wide_trial') if key(r)==(p,b)]
            if [x['trial'] for x in trials]!=list(range(6)):raise RuntimeError('Missing AR trials')
            baseline=[r for r in events('wide_trial') if not r['rows']][0]['outputs']
            for x in trials:
                if (x['repaired']!=32 or x['pairs']!=(31//b if b else 0) or x['pending']!=32-x['pairs']*b or
                        len(x['gaps_ms'])!=32 or len(x['inputs'])!=32 or len(x['outputs'])!=32 or
                        x['inputs'][1:]!=x['outputs'][:-1] or x['wall_ms']<=x['drain_ms'] or
                        (p=='grouped' and x['outputs']!=baseline)):
                    raise RuntimeError('Invalid AR, drain or grouped trajectory')
            measured=trials[1:]
            times=[x['wall_ms'] for x in measured]
            gaps=sorted(g for x in measured for g in x['gaps_ms'])
            record.update(wall_ms=times,tps=32000/statistics.median(times),
                          drain_ms=statistics.median(x['drain_ms'] for x in measured),
                          pending=trials[0]['pending'],gap_p95_ms=gaps[151],gap_max_ms=max(gaps),
                          equal_ar=sum(x['outputs']==baseline for x in measured),
                          repeatable=all(x['outputs']==trials[0]['outputs'] for x in measured))
        report[f'{p}-{b}']=record
    if ({key(x) for x in events('wide_scores')}!=expected or len(events('wide_scores'))!=len(expected)
            or len(events('wide_check'))!=len(expected)*len(histories)
            or len(events('wide_trial'))!=(6*len(expected) if timed else 0)):
        raise RuntimeError('Incomplete joint projection sweep')
    return dict(arms=report,depth=depth['r2_vs_r4'])


def final_numbers(prompt,answers):
    gold={'explain':[36,40],'formula':[36,40],'receipt':[36,40],'parts':[72,78],'boxes':[60,69]}[prompt]
    if len(answers)!=len(gold):raise RuntimeError('Expected both Agent turns')
    numbers=[re.findall(r'(?<![\d.])-?\d+(?:\.\d+)?',a) for a in answers]
    return [bool(v) and float(v[-1])==g for v,g in zip(numbers,gold)]


def selective_summary(rows,name,dedicated=False):
    prompt,arm=name.split('-')
    selected=arm!='strict'
    def events(key):return [x for x in rows if x['event']==key]
    work=[w for w in events('kv_work') if w['consumer_enabled']]
    if not work or any(w['history_pauses']!=w['history_resumes'] or w['discarded_repair_rounds'] or
                       w['discarded_foreground_rounds'] for w in work):
        raise RuntimeError('Incomplete adaptive KV accounting')
    pairs=events('selected_pair')
    if selected:
        if (events('consumer_guard') or events('recovery_complete') or events('lookahead_pair') or
                any(w[k] for w in work for k in ('strict_repair_rounds','catchup_rounds','history_pauses',
                                                'fixed_replay_rounds','background_secondary_rounds'))):
            raise RuntimeError('Unexpected historical closure or blocking recovery')
        target={'reuse':2,'r3':3,'r4':4}[arm]
        total=sum(x['rows']*(x['depth']-2) for x in pairs)
        if any(sum(w[k] for w in work)!=total for k in ('optional_reserved_rounds','background_primary_rounds','truncated_rounds')):
            raise RuntimeError('Unexpected work outside selected rows')
        exited=set()
        for x in rows:
            if x['event'] in ('agent_trial','kv_work'):exited.clear()
            if x['event']=='token_output_commit':
                if not x['selected_history']:raise RuntimeError('Selected policy bypassed')
                if x['depth']==2:exited.add(x['position'])
            if x['event']!='selected_pair':continue
            p=x['positions']
            if (target==2 or not x['committed'] or x['depth']!=target or not 1<=len(p)<=3 or
                    len(p)!=x['rows'] or len(x['scores'])!=len(p) or p!=sorted(set(p)) or
                    not exited.issuperset(p) or max(p)>=x['current'] or x['query_position']+1!=x['current'] or
                    x['observations']<6 or min(x['scores'])<.01 or x['candidates']<len(p)):
                raise RuntimeError('Invalid sparse prediction or repeated row')
            exited.difference_update(p)
    elif pairs or events('selected_probe'):
        raise RuntimeError('Strict reference admitted mixed rows')
    if prompt=='quality':
        cfg,=events('accuracy_config')
        summary,=events('accuracy_summary')
        expected='selected_dedicated' if dedicated else 'selected_history'
        if (cfg['accuracy_kind']!=expected or cfg.get('dedicated_cuda',False)!=dedicated or len(work)!=cfg['examples'] or
                summary['scored_tokens']!=64*len(work) or len(events('accuracy_token'))!=summary['scored_tokens']):
            raise RuntimeError('Unmatched teacher-forced histories')
        if dedicated:
            timing=events('matched_decode')
            if (events('resource_sample') or len(timing)!=len(work)*2 or
                    any(x['tokens']!=64 or x['decode_ms']<=0 for x in timing) or
                    (arm in ('r3','r4') and not any(x['rows']>1 for x in pairs))):
                raise RuntimeError('Missing dedicated CUDA comparison')
        return dict(summary=summary,paired_rows=sum(x['rows'] for x in pairs),graphs=len(pairs))
    if ([x['trial'] for x in events('agent_trial')]!=list(range(4)) or
            [x['trial'] for x in events('agent_trial_end')]!=list(range(4)) or
            (selected and len(events('selected_probe'))!=2)):
        raise RuntimeError('Incomplete Agent sample')
    metrics=[]
    for start,end in zip(events('agent_trial'),events('agent_trial_end')):
        trial=[x for x in rows if start['event_seq']<x['event_seq']<end['event_seq']]
        def get(key):return [x for x in trial if x['event']==key]
        h,=get('agent_handoff')
        calls=[(x['name'],x['arguments'],x['value']) for x in get('agent_math')]
        answers=[x['answer'] for x in get('agent_answer')]
        if len(calls)!=3 or (not selected and h['length']!=h['exact_prefix']):
            raise RuntimeError('Missing calls or incomplete Strict prefix')
        paired=get('selected_pair')
        metrics.append(dict(wall_ms=end['wall_ms'],generated=len(get('agent_sample')),tools=calls,answers=answers,
                            last_number_correct=final_numbers(prompt,answers),handoff_ms=h['elapsed_ms'],
                            widths=[x['rows'] for x in paired],guards=len(get('consumer_guard')),
                            recovered_rounds=sum(x['rows']*(x['depth']-2) for x in paired)))
    return metrics


def wide_r4_summary(rows,name):
    def events(key):return [x for x in rows if x['event']==key]
    if (any(x['depth']!=4 for x in events('agent_sample')) or events('lookahead_pair') or
            len(events('agent_probe'))!=1 or len(events('agent_final_probe'))!=1 or
            [x['trial'] for x in events('agent_trial')]!=list(range(4)) or
            [x['trial'] for x in events('agent_trial_end')]!=list(range(4))):
        raise RuntimeError('Missing Full R4 Agent reference')
    metrics=[]
    for start,end in zip(events('agent_trial'),events('agent_trial_end')):
        def get(key):return [x for x in events(key) if start['event_seq']<x['event_seq']<end['event_seq']]
        h,=get('agent_handoff')
        calls=[(x['name'],x['arguments'],x['value']) for x in get('agent_math')]
        answers=[x['answer'] for x in get('agent_answer')]
        if len(calls)!=3 or h['length']!=h['exact_prefix']:raise RuntimeError('Invalid R4 reference handoff')
        metrics.append(dict(wall_ms=end['wall_ms'],generated=len(get('agent_sample')),tools=calls,answers=answers,
                            last_number_correct=final_numbers(name.split('-')[0],answers)))
    return metrics


def wide_agent_summary(rows,name,controls):
    prompt,mode,cap=name.split('-')
    def events(key):return [x for x in rows if x['event']==key]
    config,=events('consumer_config')
    if config['lookahead']['projection']!=mode or config['lookahead']['max_paired_rows']!=int(cap):
        raise RuntimeError('Agent projection override ignored')
    work,=events('kv_work')
    if (work['discarded_repair_rounds'] or work['discarded_foreground_rounds'] or
            work['history_pauses']!=work['history_resumes'] or len(events('agent_trial_end'))!=4 or
            len(events('agent_final_probe'))!=1 or len(events('agent_probe'))!=1):
        raise RuntimeError('Incomplete Agent run or lost repair')
    metrics=[]
    for start,end in zip(events('agent_trial'),events('agent_trial_end')):
        trial=[x for x in rows if start['event_seq']<x['event_seq']<end['event_seq']]
        get=lambda k:[x for x in trial if x['event']==k]
        calls=[(x['name'],x['arguments'],x['value']) for x in get('agent_math')]
        answers=[x['answer'] for x in get('agent_answer')]
        samples=[x['selected_id'] for x in get('agent_sample')]
        decisions=[(x['position'],x['round_begin'],x['depth'],x['exit']) for x in get('token_exit_decision')]
        paired=get('lookahead_pair')
        h,=get('agent_handoff')
        if (len(calls)!=3 or len(answers)!=2 or not decisions or h['length']!=h['exact_prefix'] or
                any(not x['exact'] or not 1<=x['rows']<=int(cap) or x['projection']!=mode or
                    x['recovered']+x['rows']-1>x['target'] or x['target']>=x['current'] for x in paired)):
            raise RuntimeError('Bad wide Agent work or handoff')
        base=controls.setdefault((prompt,cap,end['trial']),(calls,answers,samples,decisions))
        # Score the last numeric answer separately from strict trajectory agreement.
        metrics.append(dict(wall_ms=end['wall_ms'],generated=len(samples),handoff_ms=h['elapsed_ms'],
                            widths=[x['rows'] for x in paired],tools=calls,answers=answers,
                            last_number_correct=final_numbers(prompt,answers),
                            tools_same=calls==base[0],answers_same=answers==base[1],
                            ids_same=samples==base[2],decisions_same=decisions==base[3]))
    return metrics



def live_summary(rows):
    meta,=[r for r in rows if r['event']=='throughput_inputs']
    repeats=meta['measured_passes']
    if repeats!=6 or meta['warmup_passes']!=1:raise RuntimeError('Invalid live trials')
    pending=[];groups={i:[] for i in range(5)}
    for r in rows:
        if r['event']=='lookahead_pair':pending.append(r)
        if r['event']!='live_recovery':continue
        cap=r['cap']
        covered=[]
        for p in pending:
            width=p['rows']
            end=p['recovered']+width
            if not p['exact'] or not 1<=width<=cap or not end<=p['target']+1<=p['current']:
                raise RuntimeError('Illegal live span')
            covered.extend(range(p['recovered'],end))
        if (r['steps']!=32 or r['trial']!=len(groups[cap]) or r['reference']!=(cap==4) or
            covered!=list(range(128,128+len(covered))) or r['background']!=len(covered)*2 or
            r['catchup']+r['background']!=(0 if cap==4 else 64) or
            r['pending_at_last_output']*2!=r['catchup'] or r['wall_ms']<=r['drain_ms'] or
            len(r['output_gaps_ms'])!=32 or len(r['outputs'])!=32 or len(r['inputs'])!=32 or
            (cap!=4 and r['inputs'][1:]!=r['outputs'][:-1])):
            raise RuntimeError('Live output or work mismatch')
        for key,n in [('kv_fp16',32*4*24*4096),('probe_fp32',49152),('r2_logits',0 if cap==4 else 32*49152)]:
            if r[key]['values']!=n or r[key]['changed']:raise RuntimeError('Live numerical drift')
        groups[cap].append((r,[p['rows'] for p in pending]))
        pending=[]
    if pending or len(groups[4])!=1:raise RuntimeError('Missing Full R4 replay')
    result={}
    for cap in range(4):
        series=groups[cap]
        if len(series)!=repeats+1 or any(r['inputs']!=groups[4][0][0]['inputs'] or
              r['outputs']!=groups[0][0][0]['outputs'] for r,_ in series):
            raise RuntimeError('Missing live sample or changed token stream')
        timed=series[1:]
        widths=[w for _,items in timed for w in items]
        if cap>0 and (not widths or max(widths)!=cap):raise RuntimeError('Missing requested joint width')
        gaps=sorted(x for r,_ in timed for x in r['output_gaps_ms'])
        walls=[r['wall_ms'] for r,_ in timed]
        result[str(cap)]={'wall_samples_ms':walls,'tps':32000/statistics.median(walls),
            'prefill_decode_tps':32000/statistics.median(r['prefill_ms']+r['wall_ms'] for r,_ in timed),
            'widths':[w for _,w in timed],'p95_output_ms':gaps[int(.95*len(gaps))],
            **{k:statistics.median(r[k] for r,_ in timed) for k in ('drain_ms','background','catchup','pending_at_last_output')}}
    return result


def loop_summary(rows):
    """Validate balanced schedules and report fully drained decode rates."""
    expected={'native':(32,0,0,0,0), 'full':(32,0,0,0,32), 'shallow':(32,0,0,0,32),
              'serial':(64,0,32,32,64), 'delayed4':(40,0,32,8,40), 'paired':(33,31,32,32,64)}
    final,=[r for r in rows if r['event']=='loop_summary']
    backend,=[r for r in rows if r['event']=='cuda_backend']
    native,=[r for r in rows if r['event']=='native_context']
    if (backend['role']!='foreground' or not backend['native_kv_available'] or
        native['sequences']!=1 or not native['fp16_kv'] or native['engine']!='llama_decode'):
        raise RuntimeError('Expected one primary and one native control')
    meta,=[r for r in rows if r['event']=='throughput_inputs']
    # Retain replay support for archived six-arm runs.
    multi=meta['measured_passes']==8
    if multi:expected.update(pack2=(33,16,32,17,49),pack3=(33,11,32,12,44))
    arms=len(expected)
    passes=range(arms+1)
    inputs=meta['input_ids']
    if (not final['paired_verified'] or final['pending'] or len(inputs)!=172 or
        meta['warmup_passes']!=1 or meta['measured_passes']!=arms):
        raise RuntimeError('Unverified loop run')
    boundary=[r for r in rows if r['event']=='loop_boundary']
    if len(boundary)!=arms-4 or {r['path'] for r in boundary}!=set(list(expected)[4:]):
        raise RuntimeError('Incomplete boundary run')
    for r in boundary:
        counts=[r[k]['values'] for k in ('kv_fp16','probe_fp32','r2_logits')]
        pair=r['path']!='delayed4'
        if multi and r['path'] in ('pack2','pack3'):
            if r['width_counts']!=([18,0,17,0] if r['path']=='pack2' else [23,1,0,11]):
                raise RuntimeError('Missing non-power-of-two tail handling')
        if (counts!=[35*4*24*4096,49152,35*49152] or r['steps']!=35 or
            r['pending_at_last_output']!=(1 if pair else 3) or r['graphs']!=(36 if pair else 45) or
            any(r[k]['changed'] for k in ('kv_fp16','probe_fp32','r2_logits'))):
            raise RuntimeError('Boundary recovery mismatch')
    def table(event):
        vals=[r for r in rows if r['event']==event]
        data={(r['ar'],r['trial'],r['path']):r for r in vals}
        if len(vals)!=len(data) or len(vals)!=2*len(passes)*(arms if event=='loop_trial' else arms-3):
            raise RuntimeError('Missing or repeated loop records')
        return data
    trials,kv,outputs=map(table,['loop_trial','loop_kv_check','loop_output_check'])
    quality=[r for r in rows if r['event']=='loop_depth_gap']
    if len(quality)!=2*len(passes):raise RuntimeError('Missing depth comparison')
    result={}
    for ar in (False,True):
        mode=result['greedy' if ar else 'fixed']={}
        for index,(path,counts) in enumerate(expected.items()):
            series=[trials[ar,t,path] for t in passes]
            for t,r in enumerate(series):
                if multi and path in ('pack2','pack3'):
                    widths=[16,1,15,0] if path=='pack2' else [21,1,0,10]
                    if r['width_counts']!=widths or r['peak_pending']!=int(path[-1]):
                        raise RuntimeError('Unexpected queue or joint graph widths: '+path)
                if (r['warmup']!=(t==0) or r['steps']!=32 or r['wall_ms']<=r['drain_ms'] or
                    r['order']!=(index-t)%arms or r['pending_at_last_output']!={'serial':1,'paired':1,'delayed4':4,'pack2':1,'pack3':1}.get(path,0) or
                    not 0<r['workspace_ms']<r['wall_ms'] or not 0<r['backend_ms']<=r['wall_ms'] or
                    len(r['output_gaps_ms'])!=32 or len(r['outputs'])!=32 or len(r['inputs'])!=32 or
                    tuple(r[k] for k in ('graphs','pairs','repaired','repair_batches','commits'))!=counts):
                    raise RuntimeError('Incorrect loop accounting: '+path)
                ref=trials[ar,t,'native' if path in ('native','full') else 'shallow']
                if (r['inputs']!=ref['inputs'] or r['outputs']!=ref['outputs'] or
                    (ar and r['inputs'][1:]!=r['outputs'][:-1]) or
                    (not ar and r['inputs']!=inputs[128:160])):
                    raise RuntimeError('Unexpected token stream: '+path)
            timed=series[1:]
            walls=[r['wall_ms'] for r in timed]
            gaps=sorted(ms for r in timed for ms in r['output_gaps_ms'])
            stats=mode[path]={k:statistics.median(r[k] for r in timed) for k in
                              ('prefill_ms','drain_ms','graph_ms','backend_ms','workspace_ms','readback_ms','wall_ms')}
            stats.update(tps=32000/statistics.median(walls),wall_samples_ms=walls,
                         graphs=counts[0],paired_graphs=counts[1],p95_output_ms=gaps[int(.95*len(gaps))],
                         p50_output_ms=statistics.median(gaps),max_output_ms=gaps[-1],
                         prefill_decode_tps=32000/statistics.median(r['prefill_ms']+r['wall_ms'] for r in timed),
                         repeatable=all(r['outputs']==series[0]['outputs'] for r in timed))
            if multi:stats.update(width_counts=series[0]['width_counts'],peak_pending=series[0]['peak_pending'])
            if path=='shallow':
                for t,r in enumerate(series):
                    q,=[x for x in quality if x['trial']==t and x['ar']==ar]
                    if (q['same_history']!=r['inputs'] or len(q['r4_top1'])!=32 or
                        (not ar and q['r4_top1']!=trials[ar,t,'full']['outputs']) or
                        q['matching_top1']!=sum(a==b for a,b in zip(q['r4_top1'],r['outputs']))):
                        raise RuntimeError('Different depth comparison history')
                subset=[x for x in quality if x['ar']==ar and x['trial']>0]
                stats.update(r4_matching_top1=statistics.median(x['matching_top1'] for x in subset),
                             mean_kl_r4_r2=statistics.median(x['mean_kl_r4_r2'] for x in subset))
            if index<3:continue
            checks=[kv[ar,t,path] for t in passes]
            out=[outputs[ar,t,path] for t in passes]
            if any(x['kv_fp16']['values']!=32*4*24*4096 or x['probe_fp32']['values']!=49152 or
                   x['reference_input_ids']!=r['inputs'] or y['r2_logits']['values']!=32*49152 or
                   not y['same_top1'] for x,y,r in zip(checks,out,series)):
                raise RuntimeError('Incomplete equivalence check')
            for field,values in [('kv_fp16',checks),('probe_fp32',checks),('r2_logits',out)]:
                stats[field]={'values_per_trial':values[0][field]['values'],
                              'max_changed':max(r[field]['changed'] for r in values),
                              'max_abs':max(r[field]['max_abs'] for r in values)}
                if stats[field]['max_changed']:
                    raise RuntimeError('Mixed graph drift in '+field)
    return result


def main():
    global GPU
    import fcntl
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True);parser.add_argument('--build-label',required=True)
    parser.add_argument('--suite',choices=['accuracy','system','kv','agent','speed','loop','recovery','consumer','lookahead','packing','agent-pack','partial','wide','wide-quality','wide-agent','wide-r4','selective','selective-quality','selective-dedicated','decode-cold','decode-profile','decode-controls','decode-meter','decode-ablation'],default='accuracy')
    parser.add_argument('--gpu-uuid',default=GPU)
    args=parser.parse_args()
    if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',args.gpu_uuid):raise ValueError('Explicit GPU UUID required')
    GPU=args.gpu_uuid
    if socket.gethostname()!='flint-1058' or Path.cwd().resolve()!=ROOT:raise RuntimeError('Wrong host/root')
    if any(not re.fullmatch('[a-z0-9][a-z0-9_-]{0,50}',v) for v in (args.label,args.build_label)):raise ValueError('Unsafe identity')
    output=ROOT/'results'/args.label
    if output.exists():raise FileExistsError('Never overwrite evidence')
    build_record=json.loads((ROOT/'results'/args.build_label/'build.json').read_text())
    binary=ROOT/'build/cuda-accuracy/heteroloop_cuda_cli';model=ROOT/'models/ouro-q4.gguf'
    if build_record['status']!='pass' or digest(binary)!=build_record['binary_sha256'] or digest(model)!=MODEL_SHA:raise RuntimeError('Build/model identity mismatch')
    env=os.environ.copy();prefix=ROOT/'toolchain/env'
    (ROOT/'cache/cuda').mkdir(parents=True,exist_ok=True)
    env.update(CUDA_VISIBLE_DEVICES=GPU,PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(ROOT/'tmp'),XDG_CACHE_HOME=str(ROOT/'cache'),
        CUDA_CACHE_PATH=str(ROOT/'cache/cuda'),
        LD_LIBRARY_PATH=':'.join(map(str,[binary.parent/'bin',prefix/'lib',prefix/'targets/x86_64-linux/lib'])))
    common=[str(binary),'--model',str(model),'--capacity','512']
    cases=[
        ('e1-primary','e1_equiv',['--ablation','B0','--config','configs/demo_b0.json','--e1-recovery-lane','primary']),
        ('e1-secondary','e1_equiv',['--ablation','B0','--config','configs/demo_b0.json','--e1-recovery-lane','secondary']),
        ('accuracy-r4','accuracy',['--experiment','custom','--config','configs/cuda_accuracy_r4.json','--dataset-file','prompts/accuracy_smoke.jsonl','--max-examples','3']),
        ('accuracy-r2','accuracy',['--experiment','custom','--config','configs/cuda_accuracy_r2_async.json','--dataset-file','prompts/accuracy_smoke.jsonl','--max-examples','3']),
        ('accuracy-repaired-prefix','accuracy',['--experiment','custom','--config','configs/cuda_accuracy_r2_async.json','--dataset-file','prompts/accuracy_smoke.jsonl','--max-examples','3','--accuracy-kind','repaired_prefix','--tool-window-ms','400']),
        ('accuracy-adaptive','accuracy',['--experiment','custom','--config','configs/v1_full.json','--dataset-file','prompts/accuracy_smoke.jsonl','--max-examples','3']),
        ('accuracy-token-force-r4','accuracy',['--experiment','custom','--config','configs/token_adaptive.json','--dataset-file','prompts/accuracy_smoke.jsonl','--max-examples','3','--token-exit-config','experiments/token_exit/force_continue.json','--allow-r1-exit','true']),
        ('accuracy-token-confidence','accuracy',['--experiment','custom','--config','configs/token_adaptive.json','--dataset-file','prompts/accuracy_smoke.jsonl','--max-examples','3','--token-exit-config','experiments/token_exit/experimental_logits.json']),
        ('toolwait-secondary','e52_toolwait',['--experiment','custom','--config','configs/cuda_accuracy_r2_async.json','--tool-window-ms','400']),
        ('baseline-reference-first','baseline',['--ablation','B0','--config','configs/demo_b0.json','--warmup-tokens','2','--measure-tokens','8','--baseline-order','reference_first']),
        ('baseline-runtime-first','baseline',['--ablation','B0','--config','configs/demo_b0.json','--warmup-tokens','2','--measure-tokens','8','--baseline-order','runtime_first']),
        ('generate-r4','generate',['--ablation','B0','--config','configs/demo_b0.json','--max-new-tokens','8']),
        ('generate-token-confidence','generate',['--experiment','custom','--config','configs/token_adaptive.json','--token-exit-config','experiments/token_exit/experimental_logits.json','--max-new-tokens','8'])]
    if args.suite=='lookahead':
        controls={}
        lookahead_args=['--experiment','custom','--consumer-config','experiments/consumer/lookahead.json',
                '--affinity-mode','bidirectional','--dataset-file','prompts/kv_invalidation.jsonl','--max-examples','1']
        fixed=['--config','configs/cuda_accuracy_r2_async.json','--accuracy-kind','repaired_prefix','--tool-window-ms','0']
        guard=['--config','configs/token_adaptive.json','--token-exit-config','experiments/token_exit/experimental_logits.json']
        cases=[('lookahead-'+key+'-'+timing,'accuracy',lookahead_args+extra+['--timing-policy',timing])
               for key,extra in [('fixed',fixed),('guard',guard)] for timing in ('on_demand','demand_aware')]
    if args.suite=='consumer':
        def consumer(key):
            return ['--consumer-config','experiments/consumer/'+key+'.json']
        fixed=['--experiment','custom','--config','configs/cuda_accuracy_r2_async.json','--max-gpu-batch','1',
               '--dataset-file','prompts/kv_invalidation.jsonl','--max-examples','1',
               '--accuracy-kind','repaired_prefix','--tool-window-ms','1000']
        cases=[('consumer-'+key.replace('_','-'),'accuracy',fixed+consumer(key))
               for key in ('full','selected','partial','window','no_time')]
        dynamic=['--experiment','custom','--config','configs/token_adaptive.json','--token-exit-config']
        joint=dynamic+['experiments/token_exit/joint_chunk.json']+consumer('window')
        cases.extend([
            ('consumer-guard','accuracy',dynamic+['experiments/token_exit/experimental_logits.json',
              '--dataset-file','prompts/kv_invalidation.jsonl','--max-examples','1']+consumer('no_time')),
            ('consumer-generate','generate',joint+['--max-new-tokens','8']),
            ('consumer-agent','agent',joint+['--prompt-file','prompts/agent_math.json','--max-new-tokens','96'])])
    if args.suite=='recovery':
        cases=[('recovery-contract','accuracy',['--experiment','custom','--config','configs/cuda_accuracy_r2_async.json',
                '--timing-policy','on_demand','--max-gpu-batch','1','--dataset-file','prompts/kv_invalidation.jsonl',
                '--max-examples','1','--accuracy-kind','recovery_contract','--tool-window-ms','3000'])]
    if args.suite in ('wide','wide-quality'):
        opts=['--experiment','custom','--config','configs/cuda_accuracy_r2_async.json','--affinity-mode','bidirectional',
              '--timing-policy','on_demand','--max-span-len','32','--strict-batch','32']
        cases=([('wide','throughput',opts+['--prompt-file','prompts/throughput.txt','--throughput-path','wide','--prefill-batch','128'])]
               if args.suite=='wide' else [('wide-quality','accuracy',opts+['--dataset-file','prompts/wide_validation.jsonl','--accuracy-kind','joint_projection'])])
    if args.suite in ('selective','selective-quality','selective-dedicated'):
        def prediction(arm):
            policy='lookahead_multi' if arm=='strict' else 'selected_'+arm
            return (['--experiment','custom','--config','configs/token_adaptive.json',
                     '--token-exit-config','experiments/token_exit/experimental_logits.json',
                     '--consumer-config',f'experiments/consumer/{policy}.json','--max-span-len','32']+
                    (['--joint-projection','native','--joint-rows','7'] if arm=='strict' else []))
        arms=('r3','r4','reuse','strict')
        if args.suite=='selective':
            cases=[(f'{prompt}-{arm}','agent',prediction(arm)+['--agent-handoff','1','--agent-trials','3',
                    '--max-new-tokens','128','--prefill-batch','128','--prompt-file',f'prompts/agent_{prompt}.json'])
                   for prompt in ('explain','formula','parts','boxes','receipt') for arm in arms]
        else:
            cases=[(f'quality-{arm}','accuracy',prediction(arm)+['--dataset-file','prompts/wide_validation.jsonl',
                    '--accuracy-kind','selected_dedicated' if args.suite=='selective-dedicated' else 'selected_history']) for arm in arms]
    if args.suite in ('decode-profile','decode-controls','decode-cold','decode-meter','decode-ablation'):
        opts=['--experiment','custom','--config','configs/token_adaptive.json',
              '--token-exit-config','experiments/token_exit/experimental_logits.json',
              '--consumer-config','experiments/consumer/selected_reuse.json','--max-span-len','32',
              '--dataset-file','prompts/wide_validation.jsonl']
        arms=('reuse','full','fixed2','guard2') if args.suite=='decode-profile' else ('staged4','quiet','native')
        if args.suite=='decode-meter':arms=('full','reuse')
        if args.suite=='decode-ablation':arms=('generic','direct','resident','reuse')
        cases=([('quality-reuse','accuracy',opts+['--accuracy-kind','selected_dedicated'])] if args.suite=='decode-cold' else
               [(arm,'accuracy',opts+['--accuracy-kind','decode_profile','--decode-control',arm]) for arm in arms])
    if args.suite=='wide-r4':
        cases=[(f'{prompt}-r4','agent',['--ablation','B0','--config','configs/demo_b0.json',
                '--agent-handoff','1','--agent-trials','3','--max-new-tokens','128','--prefill-batch','128',
                '--prompt-file',f'prompts/agent_{prompt}.json','--max-span-len','32'])
               for prompt in ('explain','formula','parts','boxes','receipt')]
    if args.suite=='wide-agent':
        controls={}
        cases=[]
        for prompt,cap in [('explain',7),('formula',7),('parts',7),('boxes',7),('receipt',7),('explain',15)]:
            for mode in ('grouped','native'):
                cases.append((f'{prompt}-{mode}-{cap}','agent',['--experiment','custom','--config','configs/token_adaptive.json',
                    '--agent-handoff','1','--agent-trials','3','--max-new-tokens','128','--prefill-batch','128',
                    '--prompt-file',f'prompts/agent_{prompt}.json','--token-exit-config','experiments/token_exit/experimental_logits.json',
                    '--consumer-config','experiments/consumer/lookahead_multi.json','--max-span-len','32',
                    '--joint-projection',mode,'--joint-rows',str(cap)]))
    if args.suite=='packing':
        cases=[('live-recovery','throughput',['--experiment','custom','--config','configs/cuda_accuracy_r2_async.json',
                '--affinity-mode','bidirectional','--consumer-config','experiments/consumer/lookahead_multi.json',
                '--prompt-file','prompts/throughput.txt','--throughput-path','recovery','--prefill-batch','128'])]
    if args.suite=='loop':
        cases=[('loop-suite','throughput',['--experiment','custom','--config','configs/cuda_accuracy_r2_async.json',
                '--timing-policy','on_demand','--prompt-file','prompts/throughput.txt',
                '--throughput-path','loop-suite','--prefill-batch','128'])]
    if args.suite=='speed':
        controls={}
        full=['--ablation','B0','--config','configs/demo_b0.json']
        joint=['--experiment','custom','--config','configs/token_adaptive.json','--token-exit-config','experiments/token_exit/joint_chunk.json']
        agent=['--prompt-file','prompts/agent_math.json','--max-new-tokens','96','--prefill-batch','128']
        cases=[]
        for path,b in [('native',128),('staged',128),('runtime',128),('runtime',1),('joint',128),('serial',128),('continuous',128)]:
            opts=['--prompt-file','prompts/throughput.txt','--throughput-path',path,'--prefill-batch',str(b)]
            cases.append((path+'-'+str(b),'throughput',opts+(joint if path=='joint' else full)))
        cases.extend([('agent-full','agent',agent+full),('agent-joint','agent',agent+joint),
                      ('e1-primary','e1_equiv',full+['--e1-recovery-lane','primary'])])
    if args.suite in ('agent-pack','partial'):
        controls={}
        repeats=5
        common_agent=['--max-new-tokens','128','--prefill-batch','128','--agent-trials',str(repeats)]
        def adaptive_agent(consumer,guard='experimental_logits'):
            return ['--experiment','custom','--config','configs/token_adaptive.json',
                    '--token-exit-config',f'experiments/token_exit/{guard}.json',
                    '--consumer-config',f'experiments/consumer/{consumer}.json']
        adaptive=adaptive_agent('lookahead_multi')
        full=['--ablation','B0','--config','configs/demo_b0.json']
        cases=[]
        two=adaptive_agent('lookahead_two')
        joint=adaptive_agent('lookahead_two','agent_joint')
        demand=['--timing-policy','on_demand']
        # Formula covers the 256-wide FlashAttention dispatch boundary.
        for prompt in ['formula','explain','math','receipt']:
            for arm,options in [('demand',adaptive+demand),('two',two),('one',adaptive+['--max-gpu-batch','1']),
                                ('three',adaptive),('r4',full),('replay',adaptive+demand),
                                ('joint-demand',joint+demand),('joint',joint)]:
                if prompt in ('math','receipt') and arm not in ('r4','two','demand'):continue
                if prompt=='formula' and arm in ('one','replay'):continue
                if prompt=='explain' and arm.startswith('joint'):continue
                cases.append((prompt+'-'+arm,'agent',common_agent+['--prompt-file','prompts/agent_'+prompt+'.json',
                    '--agent-handoff','0' if arm=='replay' else '1']+options))
        if args.suite=='partial':
            choices=[('explain-demand',1),('explain-demand',32),('explain-two',1),('explain-two',32),
                     ('explain-r4',32),('explain-replay',32),('formula-demand',1),('formula-demand',32)]
            base={name:options for name,_,options in cases}
            cases=[(name+'-'+str(width),'agent',base[name]+['--max-span-len','32','--strict-batch',str(width)])
                   for name,width in choices]
    if args.suite=='agent':
        agent=['--prompt-file','prompts/agent_math.json','--max-new-tokens','96']
        full=['--ablation','B0','--config','configs/demo_b0.json']
        cases=[
            ('agent-full','agent',agent+full),
            ('agent-cold','agent',agent+full+['--prefix-reuse','0']),
            ('agent-joint','agent',agent+['--experiment','custom','--config','configs/token_adaptive.json',
                '--token-exit-config','experiments/token_exit/joint_chunk.json']),
            ('agent-secondary','agent',agent+['--experiment','custom','--config','configs/token_adaptive.json',
                '--config','configs/ablation_gpu_only_affinity.json','--timing-policy','immediate',
                '--token-exit-config','experiments/token_exit/joint_chunk.json']),
            ('agent-auto','agent',['--prompt-file','prompts/agent_math_auto.json','--max-new-tokens','96']+full),
            ('e1-primary','e1_equiv',['--ablation','B0','--config','configs/demo_b0.json','--e1-recovery-lane','primary'])]
        controls={}
    if args.suite=='system':
        cases=[
            ('matrix-b0-b5','e6_matrix',['--tool-window-ms','400']),
            ('demand-wait-zero','e52_toolwait',['--experiment','custom','--config','configs/cuda_accuracy_r2_async.json','--tool-window-ms','0']),
            ('demand-wait-long','e52_toolwait',['--experiment','custom','--config','configs/cuda_accuracy_r2_async.json','--tool-window-ms','1000']),
            ('on-demand-wait','e52_toolwait',['--experiment','custom','--config','configs/cuda_accuracy_r2_async.json','--timing-policy','on_demand','--tool-window-ms','400']),
            ('e1-secondary-context-boundary','e1_equiv',['--prompt-file','prompts/agent_tool_32.txt','--ablation','B0','--config','configs/demo_b0.json','--e1-recovery-lane','secondary']),
            ('token-repaired-prefix','accuracy',['--experiment','custom','--config','configs/token_adaptive.json','--token-exit-config','experiments/token_exit/experimental_logits.json','--dataset-file','prompts/accuracy_smoke.jsonl','--max-examples','3','--accuracy-kind','repaired_prefix','--tool-window-ms','400'])]
    if args.suite=='kv':
        cases=[('kv-progressive','accuracy',['--experiment','custom','--config','configs/cuda_accuracy_r2_async.json',
                '--timing-policy','on_demand','--max-gpu-batch','1','--dataset-file','prompts/accuracy_smoke.jsonl',
                '--max-examples','3','--accuracy-kind','progressive_prefix','--tool-window-ms','2000'])]
        for repair in ('restart_full','continue_full','incremental'):
            config='experimental_logits' if repair=='incremental' else repair
            base=['--experiment','custom','--config','configs/token_adaptive.json','--token-exit-config',
                  'experiments/token_exit/'+config+'.json','--timing-policy','on_demand']
            cases.append(('kv-gen-'+repair,'generate',base+['--max-new-tokens','8']))
            cases.append(('kv-fixed-'+repair,'accuracy',base+['--dataset-file','prompts/kv_invalidation.jsonl','--max-examples','6']))
        for d in (1,2,3):
            cases.append(('kv-stale-r'+str(d),'accuracy',['--experiment','custom','--fixed-output-depth',str(d),
                '--adaptive-depth','false','--dataset-file','prompts/kv_invalidation.jsonl','--max-examples','6',
                '--accuracy-kind','kv_invalidation']))
        controls={}
    inputs=[Path(__file__),binary,model,*sorted((binary.parent/'bin').glob('lib*.so*')),*sorted((ROOT/'configs').glob('*.json')),*sorted((ROOT/'profiles').glob('*.json')),*sorted((ROOT/'prompts').glob('*')),*sorted((ROOT/'experiments/token_exit').glob('*.json'))]
    inputs.extend(sorted((ROOT/'experiments/consumer').glob('*.json')))
    hashes={str(p.relative_to(ROOT)):digest(p) for p in inputs if p.is_file()}
    result={'source_commit':build_record['source_commit'],'driver_sha256':digest(Path(__file__)),'suite_kind':args.suite,'model_sha256':MODEL_SHA,'gpu_uuid':GPU,'status':'running','runs':[],'input_sha256':hashes,'acceptance_signed':False}
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    with (ROOT/'source-build.lock').open('a+') as source_lock,(ROOT/('device-'+GPU+'.lock')).open('a+') as lock:
        fcntl.flock(source_lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);output.mkdir()
        lock.write(json.dumps({'pid':os.getpid(),'label':args.label}));lock.flush()
        try:
            for name,mode,extra in cases:
                for _ in range(60):
                    state=gpu_state()
                    if state['used_mib']<=64 and state['utilization']==0 and state['temperature_c']<=55:break
                    time.sleep(2)
                else:raise RuntimeError('Selected GPU is busy/hot; no foreign processes are terminated')
                prompt=[] if '--prompt-file' in extra else ['--prompt-file','prompts/smoke.txt']
                run=output/name;run.mkdir();command=common+prompt+['--mode',mode,'--output',str(run/'events.jsonl')]+extra
                record={'name':name,'mode':mode,'command':command,'gpu_start':state};started=time.monotonic();peak=state['temperature_c']
                print('CUDA_RUN',name,flush=True)
                with (run/'console.log').open('w') as console:
                    process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=console,stderr=subprocess.STDOUT)
                    try:
                        while process.poll() is None:
                            time.sleep(2);state=gpu_state();peak=max(peak,state['temperature_c'])
                            with (run/'gpu.jsonl').open('a') as log:log.write(json.dumps(state)+'\n')
                            if state['temperature_c']>75 or time.monotonic()-started>1800:raise RuntimeError('Owned CUDA run thermal/timeout stop')
                    finally:
                        if process.poll() is None:
                            process.terminate()
                            try:process.wait(timeout=15)
                            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=15)
                        record.update(returncode=process.returncode,wall_seconds=time.monotonic()-started,gpu_peak_c=peak)
                        (run/'exit.json').write_text(json.dumps(record,indent=2))
                if process.returncode:raise RuntimeError('CUDA CLI failed: '+name)
                rows=[json.loads(line) for line in (run/'events.jsonl').read_text().splitlines() if line.strip()]
                verify_events(rows,mode)
                if args.suite.startswith('decode-'):
                    if args.suite=='decode-cold':
                        record['selective']=selective_summary(rows,name,True)
                    else:
                        cfg,=[x for x in rows if x['event']=='decode_profile']
                        if cfg['arm']!=name or cfg['examples']!=12:raise RuntimeError('Profile arm or dataset mismatch')
                    record['events_sha256']=digest(run/'events.jsonl')
                if args.suite in ('selective','selective-quality','selective-dedicated'):
                    record['selective']=selective_summary(rows,name,args.suite=='selective-dedicated')
                    record['events_sha256']=digest(run/'events.jsonl')
                if args.suite=='consumer':
                    record['consumer']=consumer_summary(rows,mode,name)
                    record['events_sha256']=digest(run/'events.jsonl')
                if args.suite=='lookahead':
                    info=consumer_summary(rows,mode,name)
                    work=info['work']
                    def events(kind):return [r for r in rows if r['event']==kind]
                    paired=events('lookahead_pair')
                    seen=events('lookahead_observe')
                    enabled=name.endswith('demand_aware')
                    if (not enabled and (seen or paired)) or (enabled and not paired):
                        raise RuntimeError('Expected preview and joint launches only in enabled arm')
                    if (any(r['key_dims']!=256 or r['query_dims']!=256 for r in seen) or
                        any(not r['exact'] or not r['recovered']<=r['target']<r['current'] for r in paired) or
                        len({r['recovered'] for r in paired})!=len(paired) or
                        work['optional_reserved_rounds']!=2*len(paired) or work['background_primary_rounds']!=2*len(paired) or
                        work['discarded_repair_rounds'] or work['discarded_foreground_rounds'] or work['fixed_replay_rounds']):
                        raise RuntimeError('Incorrect cross-loop work or stale publication')
                    holds=events('lookahead_hold')
                    threshold=info['policy']['lookahead']['min_score']
                    if (any(r['score']>=threshold for r in holds) or
                        any(r['score']<threshold for r in events('lookahead_plan')) or
                        {r['current'] for r in holds}&{r['current'] for r in paired}):
                        raise RuntimeError('Preview threshold bypassed')
                    info.update(observations=len(seen),pairs=paired,below_threshold=len(holds))
                    if 'fixed' in name:
                        repair,=events('accuracy_repair_kv')
                        n=repair['prefix_tokens']
                        if (not repair['fp16_bitwise_equal'] or repair['fp16_words']!=n*4*24*4096 or
                            not repair['fp32_logits_bitwise_equal'] or repair['probe_logits']!=49152 or
                            work['catchup_rounds']!=2*(n-len(paired)) or work['total_rounds']!=4*n or
                            (enabled and (not holds or not any(r['current']>r['recovered']+1 for r in paired)))):
                            raise RuntimeError('Strict verification or non-adjacent refill failed')
                        info.update(strict_check=repair)
                    else:
                        commits=[(r['position'],r['depth'],r['next_token']) for r in events('token_output_commit')]
                        scores=[(r['candidate_nll'],r['kl_reference_to_candidate']) for r in events('accuracy_token')]
                        if (not scores or len(set(x[0] for x in commits))!=len(commits) or
                            not any(x[1]==2 for x in commits) or not any(x[1]>2 for x in commits) or
                            work['history_pauses']!=work['history_resumes'] or
                            controls.setdefault('guard',(commits,scores))!=(commits,scores)):
                            raise RuntimeError('Changed adaptive outputs or conditional scores')
                        info.update(commits=commits,scored_tokens=len(scores))
                    record['lookahead']=info
                    record['events_sha256']=digest(run/'events.jsonl')
                if args.suite in ('wide','wide-quality'):
                    record['wide']=wide_summary(rows,mode=='throughput')
                    record['events_sha256']=digest(run/'events.jsonl')
                elif args.suite=='packing':
                    record['packing']=live_summary(rows)
                    record['events_sha256']=digest(run/'events.jsonl')
                elif args.suite=='loop':
                    record['loop']=loop_summary(rows)
                    record['events_sha256']=digest(run/'events.jsonl')
                elif mode=='throughput':
                    tokens=next(r['input_ids'] for r in rows if r['event']=='throughput_inputs')
                    if controls.setdefault('inputs',tokens)!=tokens:raise RuntimeError('Throughput history changed')
                    graphs=checks=continuations=packed=0
                    for r in rows:
                        if r['event']=='cuda_admission':graphs+=1
                        if r['event']=='token_exit_decision':
                            checks+=1
                            continuations+=r['round_begin']>0 and r['reason']!='history_not_ready_or_changed'
                        if r['event']=='prefill_batch':packed+=int(r['packed'])
                        if r['event']=='throughput_phase':
                            r.update(graphs=graphs,checks=checks,continuations=continuations,packed=packed)
                            graphs=checks=continuations=packed=0
                            if r['phase']=='decode':
                                r['after_first_tps']=31000/(r['wall_ms']-r['first_batch_ms'])
                                r['depth_counts']=[r.get('depths',[]).count(d) for d in range(1,5)]
                            if r['path']=='native':r['native_backend_tps']=1000*r['tokens']/r['backend_ms']
                    record['phases']={}
                    path=next(r['path'] for r in rows if r['event']=='throughput_phase')
                    if path in ('runtime','joint','staged'):
                        w=next(r for r in reversed(rows) if r['event']=='kv_work')
                        record['storage']={k:w[k] for k in ('native_prefill_tokens','native_decode_tokens','exported_tokens','host_kv_payload_bytes')}
                        if path!='staged' and w['native_prefill_tokens']!=512:raise RuntimeError('Expected four native prefills')
                        if path=='runtime' and (w['native_decode_tokens']!=128 or w['exported_tokens'] or w['host_kv_payload_bytes']):raise RuntimeError('Unexpected Full R4 staging')
                        if path=='staged' and (w['native_prefill_tokens'] or w['native_decode_tokens'] or w['exported_tokens']):raise RuntimeError('Staged control bypassed')
                    for phase in ['prefill','decode','mixed']:
                        samples=[r for r in rows if r['event']=='throughput_phase' and not r['warmup'] and r['phase']==phase]
                        if not samples:continue
                        outputs=[p['top1'][-1:] if phase=='prefill' else p['top1'] for p in samples]
                        reference=controls.setdefault(phase,outputs)
                        if any(len(a)!=len(b) for a,b in zip(reference,outputs)):raise RuntimeError('Different outputs per stream')
                        median={k:statistics.median(p[k] for p in samples) for k,v in samples[0].items()
                                if type(v) in (int,float) and k not in ('schema_version','event_seq','monotonic_ms','trial')}
                        record['phases'][phase]=dict(median=median,wall_ms=[p['wall_ms'] for p in samples],depth_counts=samples[0].get('depth_counts',[]),
                            top1_agreement=[sum(x==y for x,y in zip(a,b)) for a,b in zip(reference,outputs)],
                            compared_per_trial=len(outputs[0]),repeatable=all(o==outputs[0] for o in outputs))
                        print(name,phase,round(median['tokens_per_second'],2),'tokens/s',record['phases'][phase]['top1_agreement'],flush=True)
                if mode=='agent':
                    reused=name!='agent-cold'
                    turns=[r for r in rows if r['event']=='agent_turn']
                    if any(t['prefix_reuse']!=reused or bool(t['reused'])!=(reused and bool(i or t['calls'])) for i,t in enumerate(turns)):raise RuntimeError('Unexpected prefix strategy')
                    if name!='agent-auto' and [t['calls'] for t in turns]!=[2,1]*(len(turns)//2):raise RuntimeError('Missing required tool chain')
                    record['agent_turns']=turns
                    record['tool_results']=[(r['name'],r['arguments'],r['value']) for r in rows if r['event']=='agent_math']
                    record['answers']=[r['answer'] for r in rows if r['event']=='agent_answer']
                    record['sample_depths']={str(d):sum(r['event']=='agent_sample' and r['depth']==d for r in rows) for d in range(1,5)}
                    if args.suite=='wide-r4':
                        record['wide_r4']=wide_r4_summary(rows,name)
                        record['events_sha256']=digest(run/'events.jsonl')
                    elif args.suite=='wide-agent':
                        record['wide_agent']=wide_agent_summary(rows,name,controls)
                        record['events_sha256']=digest(run/'events.jsonl')
                    elif args.suite in ('agent-pack','partial'):
                        summarize=partial_summary if args.suite=='partial' else agent_pack_summary
                        info=summarize(rows,name,controls,repeats)
                        record['agent_packing']=info
                        record['events_sha256']=digest(run/'events.jsonl')
                        print(name,round(statistics.median(t['wall_ms'] for t in info['measured']),2),
                              'ms',info['measured'][0]['pair_widths'],flush=True)
                    else:record['answers_exact']=record['answers']==['36','40']
                    if name in ('agent-full','agent-cold'):
                        identity=record['tool_results'],record['answers'],[r['selected_id'] for r in rows if r['event']=='agent_sample']
                        if controls.setdefault('reference',identity)!=identity:raise RuntimeError('Prefix reuse changed the Full R4 transcript')
                    elif name=='agent-joint' and not any(r['event']=='chunk_plan' for r in rows):raise RuntimeError('Joint chunk path missing')
                    work=next(r for r in rows if r['event']=='kv_work')
                    if not work['resident_reads']:raise RuntimeError('Missing version-checked CUDA prefix reuse')
                    if name=='agent-secondary' and not (work['native_prefill_tokens'] and work['exported_tokens']):
                        raise RuntimeError('Secondary control did not export native rows')
                    if args.suite=='agent' and not all(e['native_append'] for e in rows if e['event']=='prefill_batch'):
                        raise RuntimeError('Agent native prefill bypassed')
                if name=='accuracy-r4':
                    summary=next(r for r in rows if r['event']=='accuracy_summary')
                    if summary['logit_max_abs']!=0 or summary['top1_agreement']!=1:raise RuntimeError('Full R4 self-reference mismatch')
                if name=='accuracy-adaptive' and not any(r['event']=='model_features' and r.get('entropy') is not None and r.get('margin') is not None for r in rows):raise RuntimeError('CUDA real feature export missing')
                if name in ('accuracy-token-force-r4','accuracy-token-confidence','generate-token-confidence'):
                    decisions=[r for r in rows if r['event']=='token_exit_decision']
                    if not decisions or not all(r['quality_calibrated'] is False and r['output_committed'] is False for r in decisions):raise RuntimeError('Missing staged current-token decisions')
                    commits=[r for r in rows if r['event']=='token_output_commit']
                    if not commits or len({(r['session'],r['position']) for r in commits})!=len(commits):raise RuntimeError('Duplicate or absent token publication')
                    record['token_exit_depth_counts']={str(d):sum(r['depth']==d for r in commits) for d in range(1,5)}
                    record['continuation_decisions']=sum(r['round_begin']>0 and r['reason']!='history_not_ready_or_changed' for r in decisions)
                if name=='accuracy-token-force-r4':
                    summary=next(r for r in rows if r['event']=='accuracy_summary')
                    if summary['logit_max_abs']!=0 or summary['top1_agreement']!=1 or not any(r['round_begin']>0 for r in decisions):raise RuntimeError('Continued R4 differs from fused reference')
                if name=='e1-secondary-context-boundary':
                    positions={r['position'] for r in rows if r['event']=='e1_layer'}
                    if not positions or max(positions)<32:raise RuntimeError('Did not cross the 32-token graph bucket')
                if name=='recovery-contract':
                    probes=[r for r in rows if r['event']=='recovery_contract']
                    if [(r['dependency'],r['computed_r3'],r['computed_r4']) for r in probes]!=[('selected',1,1),('window',3,2)]:
                        raise RuntimeError('Incorrect truncated recovery footprint')
                    if any(not r['retained_lower_rounds'] or not r['strict_rejected'] or r['preview_published'] or
                           r['preview_values']!=49152 for r in probes):
                        raise RuntimeError('Mixed history bypassed isolation')
                    repair,=[r for r in rows if r['event']=='accuracy_repair_kv']
                    if (not repair['strict_bitwise_contract_checked'] or not repair['fp16_bitwise_equal'] or
                        repair['fp16_words']!=probes[0]['history']*4*24*4096):
                        raise RuntimeError('Incomplete Strict verification')
                    work=[r for r in rows if r['event']=='kv_work' and r['truncated_rounds']]
                    if not work or work[-1]['truncated_rounds']!=7 or work[-1]['approximate_targets']!=4:
                        raise RuntimeError('Incorrect repair round count')
                    if (work[-1]['discarded_repair_rounds'] or work[-1]['fixed_replay_rounds'] or
                        work[-1]['total_rounds']!=4*probes[0]['history']+7):
                        raise RuntimeError('Strict upgrade repeated or discarded repair work')
                    batches=[r for r in rows if r['event']=='recovery_complete' and r.get('dependency')=='window']
                    if len(batches)!=3 or any(x['native_exact'] or x['lane']!='secondary' for x in batches):
                        raise RuntimeError('Missing asynchronous window recovery')
                    record['probes']=probes
                    record['events_sha256']=digest(run/'events.jsonl')
                if name=='kv-progressive':
                    stages=[r for r in rows if r['event']=='progressive_prefix']
                    if [r['depth'] for r in stages]!=[3,4]*3:raise RuntimeError('Missing R3/R4 boundaries')
                    batches=[r for r in rows if r['event']=='recovery_complete']
                    if not batches or not all(r.get('explicit_targets') and r['lane']=='secondary' and r['native_exact'] for r in batches):
                        raise RuntimeError('Missing native async recovery')
                    work=[r for r in rows if r['event']=='kv_work' and r['background_secondary_rounds']]
                    if len(work)!=3 or any(r['fixed_replay_rounds'] or r['catchup_rounds'] or r['background_secondary_rounds']!=r['committed_foreground_rounds'] for r in work):
                        raise RuntimeError('Expected R2->R3->R4 without extra replay')
                if name in ('token-repaired-prefix','kv-progressive'):
                    repair=[r for r in rows if r['event']=='accuracy_repair_kv']
                    if len(repair)!=3 or not all(r['fp16_bitwise_equal'] for r in repair):raise RuntimeError('Dynamic prefix repair differs from native KV')
                    summary=next(r for r in rows if r['event']=='accuracy_summary')
                    if summary['logit_max_abs']!=0:raise RuntimeError('Dynamic repaired-prefix probe differs from reference')
                if name=='accuracy-repaired-prefix':
                    repair=[r for r in rows if r['event']=='accuracy_repair_kv']
                    if len(repair)!=3 or not all(r['fp16_words']>0 for r in repair):raise RuntimeError('No repaired-prefix KV comparisons')
                    if not any(r['event']=='recovery_complete' and r.get('lane')=='secondary' and r.get('native_exact') for r in rows):raise RuntimeError('No committed runtime secondary recovery')
                if name=='toolwait-secondary':
                    if not any(r['event']=='cuda_admission' and r['role']=='recovery' for r in rows):raise RuntimeError('No actual secondary repair')
                    record['secondary_commits']=sum(r['event']=='recovery_complete' and r.get('lane')=='secondary' for r in rows)
                if name.startswith(('kv-gen-','kv-fixed-')):
                    commits=[(r['session'],r['position'],r['depth'],r['next_token']) for r in rows if r['event']=='token_output_commit']
                    if not commits or len({t[:2] for t in commits})!=len(commits):raise RuntimeError('Duplicate or absent decoded outputs')
                    scores=[(r['id'],r['continuation_position'],r['candidate_nll'],r['kl_reference_to_candidate']) for r in rows if r['event']=='accuracy_token']
                    if controls.setdefault(mode,(commits,scores))!=(commits,scores):raise RuntimeError('Repair strategy changed depth, sampled token or conditional scores')
                    work=[r for r in rows if r['event']=='kv_work' and r['token_confidence']]
                    if len(work)!=(1 if mode=='generate' else 6):raise RuntimeError('Missing KV accounting')
                    if sum(r['committed_foreground_rounds'] for r in work)!=sum(t[2] for t in commits):raise RuntimeError('Incorrect number of published rounds')
                    if not name.endswith('restart_full'):
                        if not sum(r['history_resumes'] for r in work) or any(r['discarded_foreground_rounds'] or r['history_pauses']!=r['history_resumes'] for r in work):
                            raise RuntimeError('Expected in-place demand continuation')
                    elif not sum(r['discarded_foreground_rounds'] for r in work):raise RuntimeError('Restart control did not restart')
                    for r in work:
                        if r['total_rounds']!=sum(r[k] for k in ('foreground_rounds','catchup_rounds','background_primary_rounds','background_secondary_rounds')):
                            raise RuntimeError('Inconsistent KV accounting')
                if name.startswith('kv-stale-') and not any(r['event']=='kv_invalidation' for r in rows):
                    raise RuntimeError('Missing stale-history diagnostic')
                record['summaries']=[r for r in rows if r['event'] in ('e1_equivalence','accuracy_summary','accuracy_repair_kv','device_summary','baseline_summary','baseline_comparison','generation_summary','tool_wait','kv_work','invalidation_summary','kv_invalidation')]
                result['runs'].append(record);(output/'suite.json').write_text(json.dumps(result,indent=2));print('CUDA_PASS',name,flush=True)
            if any(digest(ROOT/name)!=sha for name,sha in hashes.items()):raise RuntimeError('Experiment input changed during suite')
            result['status']='pass'
        except BaseException as error:
            result.update(status='failed',error=str(error));raise
        finally:
            try:result['gpu_end']=gpu_state()
            except BaseException as error:
                result.update(status='failed',cleanup_error=str(error));raise
            finally:
                lock.seek(0);lock.truncate();fcntl.flock(lock,fcntl.LOCK_UN)
                (output/'suite.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
