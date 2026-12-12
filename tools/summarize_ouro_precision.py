#!/usr/bin/env python3
"""Verify CUDA precision evidence and summarize paired, fixed-history controls."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from run_cuda_accuracy_suite import digest, verify_events


def require(condition, message):
    if not condition:
        raise ValueError(message)


def select(rows, event):
    return [r for r in rows if r['event'] == event]


def key(r):
    return r['id'], r['continuation_position'], r['target']


def summarize_tokens(rows):
    mismatches = [r for r in rows if not r['top1_agreement']]
    return dict(tokens=len(rows), depth_counts=dict(Counter(r['output_depth'] for r in rows)),
                nll=mean(r['candidate_nll'] for r in rows),
                delta_nll=mean(r['candidate_nll'] - r['reference_nll'] for r in rows),
                kl=mean(r['kl_reference_to_candidate'] for r in rows),
                top1_changes=len(mismatches),
                correct_to_wrong=sum(r['reference_top1'] == r['target'] for r in mismatches),
                wrong_to_correct=sum(r['candidate_top1'] == r['target'] for r in mismatches))


def work(rows, examples):
    pairs = select(rows, 'kv_work')
    require(len(pairs) == 2 * len(examples), 'Missing reference or candidate work')
    for i, e in enumerate(examples):
        a, b = pairs[2*i:2*i+2]
        require(a['session'] == b['session'] == 'accuracy-' + e['id'], 'Session ordering')
        require(a['total_rounds'] == 4 * (e['prompt_tokens'] + e['scored_tokens'] - 1), 'R4 work')
    result = {k: sum(r[k] for r in pairs[1::2]) for k in (
        'foreground_rounds', 'catchup_rounds', 'background_primary_rounds', 'background_secondary_rounds',
        'total_rounds', 'history_resumes', 'discarded_foreground_rounds', 'discarded_repair_rounds')}
    result['r4_rounds'] = sum(r['total_rounds'] for r in pairs[::2])
    return result


def repair(rows, examples, reference):
    kv, tokens = select(rows, 'accuracy_repair_kv'), select(rows, 'accuracy_token')
    require(len(kv) == len(tokens) == len(examples), 'Missing prefix probe')
    for k, r, e in zip(kv, tokens, examples):
        require(k['id'] == e['id'] == r['id'] and k['prefix_tokens'] == e['prompt_tokens'] - 1
                and k['fp16_words'] == k['prefix_tokens'] * 4 * 24 * 4096, 'Unexpected prefix')
        require(k['fp16_bitwise_equal'] and not k['mismatched_words'] and k['probe_only']
                and r['output_depth'] == 4 and r['logit_max_abs'] == 0, 'Repair drift')
    require([key(r) for r in tokens] == [key(r) for r in reference if r['continuation_position'] == 0],
            'Repair target differs')
    return dict(probes=len(kv), prefix_tokens=sum(k['prefix_tokens'] for k in kv),
                fp16_words=sum(k['fp16_words'] for k in kv), mismatched_words=0, logit_max_abs=0)


def invalidation(rows):
    probes = select(rows, 'kv_invalidation')
    require(len(probes) == 6 and all(p['source_depth'] == 2 for p in probes), 'R2 source probes')
    result = dict(rebuilt_bitwise_equal=sum(p['rebuilt_bitwise_equal'] for p in probes),
                  strict_rejected=sum(p['stale_strict_rejected'] for p in probes),
                  changed_suffix_words=[sum(p['suffix_by_round'][i]['changed_words'] for p in probes)
                                        for i in range(4)])
    for name in ('approximate', 'source_only_stale_suffix', 'rebuilt'):
        scores = [p[name] for p in probes]
        delta = [r['candidate_nll'] - r['reference_nll'] for r in scores]
        result[name] = dict(kl=mean(r['kl_reference_to_candidate'] for r in scores),
                            top1_changes=sum(not r['top1_agreement'] for r in scores),
                            mean_delta_nll=mean(delta), target_nll_increases=sum(x > 0 for x in delta),
                            delta_nll_by_id=dict(zip([p['id'] for p in probes], delta)))
    return result


def replay(arms, decisions):
    """Select fixed-depth scores on the identical token history. No resampling or timing."""
    chosen = []
    for i, step in enumerate(decisions):
        depth = step['output_depth']
        if depth == 4:
            ref = arms['r2'][i]
            chosen.append(dict(ref, candidate_top1=ref['reference_top1'], candidate_nll=ref['reference_nll'],
                               output_depth=4, top1_agreement=True, kl_reference_to_candidate=0))
        else:
            chosen.append(arms[f'r{depth}'][i])
    return chosen


def compare(left, right):
    a, b = left['adaptive'], right['adaptive']
    diffs = [(r, s) for r, s in zip(a, b) if r['output_depth'] != s['output_depth']]
    return dict(
        r4_top1_changes=sum(r['reference_top1'] != s['reference_top1'] for r, s in zip(a, b)),
        r4_delta_nll=mean(s['reference_nll'] - r['reference_nll'] for r, s in zip(a, b)),
        adaptive_top1_changes=sum(r['candidate_top1'] != s['candidate_top1'] for r, s in zip(a, b)),
        adaptive_delta_nll=mean(s['candidate_nll'] - r['candidate_nll'] for r, s in zip(a, b)),
        depth_changes=len(diffs),
        deeper=sum(s['output_depth'] > r['output_depth'] for r, s in diffs),
        changed_positions=[dict(id=r['id'], position=r['continuation_position'], target=r['target'],
                                before=r['output_depth'], after=s['output_depth'],
                                same_r4=r['reference_top1'] == s['reference_top1']) for r, s in diffs])


def confidence(rows, scored):
    prompts = {e['id']: e['prompt_tokens'] for e in select(rows, 'accuracy_example')}
    decisions = select(rows, 'token_exit_decision')
    trace = {(r['session'], r['position'], r['depth']): r for r in decisions}
    require(len(trace) == len(decisions), 'Unexpected repeated confidence check')
    scores = {}
    for r in scored:
        position = prompts[r['id']] - 1 + r['continuation_position']
        for depth in range(2, r['output_depth'] + 1):
            d = trace['accuracy-' + r['id'], position, depth]
            expected = depth == 4 or (d['entropy'] <= 3 and d['margin'] >= 0.15)
            require(d['exit'] == expected == (depth == r['output_depth'])
                    and d['round_begin'] == (0 if depth == 2 else depth - 1), 'Exit decision mismatch')
            scores[r['id'], r['continuation_position'], depth] = {
                k: d[k] for k in ('entropy', 'margin', 'reason')}
    return scores


def analyze(folder):
    info = json.loads((folder/'manifest.json').read_text())
    require(info['status'] == 'pass', 'Incomplete suite')
    runs, temperatures = {}, []
    for name, sha in info['events'].items():
        path = folder/name/'events.jsonl'
        require(digest(path) == sha, 'Event digest mismatch')
        exit_info = json.loads((folder/name/'exit.json').read_text())
        require(exit_info['returncode'] == 0 and exit_info['gpu_start']['uuid'] == info['gpu']
                and exit_info['peak_c'] <= 75, 'Invalid exit record')
        temperatures.append(exit_info['peak_c'])
        model, arm = name.split('-')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        verify_events(rows, 'accuracy')
        runs.setdefault(model, {})[arm] = rows
    expected = {'bf16', 'q4'} | ({'deployed'} if info['sha256']['q4'] != info['deployed_sha256'] else set())
    require(set(runs) == expected, 'Missing model')
    report = dict(manifest=info, max_sampled_c=max(temperatures), models={}, pairs={}, frozen_depth_lookup={},
                  teacher_forced=True, task_accuracy_claimed=False)
    tokens, traces = {}, {}
    histories = {}
    for model, arms in runs.items():
        result = report['models'][model] = {}
        current = tokens[model] = {}
        for arm in ('r2', 'r3', 'adaptive', 'repair'):
            rows = arms[arm]
            config, = select(rows, 'accuracy_config')
            policy = config['candidate_policy']
            require(policy['timing_policy'] == 'on_demand' and config['teacher_forced'], 'Wrong policy')
            examples = select(rows, 'accuracy_example')
            history = [(e['id'], e['prompt_tokens'], e['completion_tokens_available']) for e in examples]
            require(len(examples) == 4 and histories.setdefault('examples', history) == history, 'Different examples')
            if arm == 'repair':
                require(policy['fixed_output_depth'] == 2, 'Unexpected repair source')
                result['repair'] = repair(rows, examples, current['r2'])
                continue
            scored = current[arm] = select(rows, 'accuracy_token')
            require(len(scored) == sum(e[2] for e in history), 'Missing tokens')
            keys = [key(r) for r in scored]
            require(len(set(keys)) == len(keys) and histories.setdefault('target', keys) == keys, 'Unpaired targets')
            require(all(r['output_depth'] in ({2, 3, 4} if arm == 'adaptive' else {int(arm[1])})
                        for r in scored), 'Unexpected depth')
            require(all(a['reference_top1'] == b['reference_top1'] and
                        abs(a['reference_nll'] - b['reference_nll']) <= 1e-6
                        for a, b in zip(scored, current['r2'])), 'R4 reference drift')
            result[arm] = summarize_tokens(scored)
            result[arm]['work_including_prompt'] = work(rows, examples)
        actual = current['adaptive']
        traces[model] = confidence(arms['adaptive'], actual)
        result['adaptive_top1_changes'] = [
            dict(id=r['id'], position=r['continuation_position'], depth=r['output_depth'],
                 **traces[model][r['id'], r['continuation_position'], r['output_depth']])
            for r in actual if not r['top1_agreement']]
        result['r4_nll'] = mean(r['reference_nll'] for r in actual)
        result['adaptive_by_example'] = {e[0]: summarize_tokens([r for r in actual if r['id'] == e[0]])
                                         for e in history}
        predicted = replay(current, actual)
        diff = max(abs(a['candidate_nll'] - b['candidate_nll']) for a, b in zip(actual, predicted))
        flips = sum(a['candidate_top1'] != b['candidate_top1'] for a, b in zip(actual, predicted))
        kl_diff = max(abs(a['kl_reference_to_candidate'] - b['kl_reference_to_candidate'])
                      for a, b in zip(actual, predicted))
        result['self_lookup'] = dict(max_nll_error=diff, top1_changes=flips, max_kl_error=kl_diff)
        require(diff <= 1e-6 and kl_diff <= 1e-6 and not flips, 'Fixed depths do not reproduce dynamic scores')
        result['invalidation'] = invalidation(arms['stale'])
        probes = [(r['id'], r['source_position'], r['suffix_tokens'], r['rebuilt']['target'])
                  for r in select(arms['stale'], 'kv_invalidation')]
        require(histories.setdefault('stale', probes) == probes, 'Unpaired source intervention')
    for model, current in tokens.items():
        report['frozen_depth_lookup'][model] = {
            source: summarize_tokens(replay(current, arms['adaptive'])) for source, arms in tokens.items()}
        if model != 'bf16':
            report['pairs']['bf16_to_' + model] = compare(tokens['bf16'], current)
    if 'deployed' in tokens:
        report['pairs']['q4_to_deployed'] = compare(tokens['q4'], tokens['deployed'])
    for pair, values in report['pairs'].items():
        left, right = pair.split('_to_')
        for row in values['changed_positions']:
            idx = row['id'], row['position'], min(row['before'], row['after'])
            row['first_divergence'] = {m: traces[m][idx] for m in (left, right)}
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    print(json.dumps(analyze(parser.parse_args().folder), indent=2, allow_nan=False))
