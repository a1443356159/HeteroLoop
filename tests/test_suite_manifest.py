"""Offline suite validation; never invokes SSH, ADB, or a device lock."""
import copy
import json
from pathlib import Path
import runpy
import unittest

ROOT=Path(__file__).resolve().parents[1]
suite=runpy.run_path(str(ROOT/'tools/run_plk110_suite.py'))

class ManifestTests(unittest.TestCase):
    def test_frozen_manifests_and_presets(self):
        for name in ('plk110_demo','plk110_ablation'):
            value=suite['validate_manifest'](json.loads((ROOT/'experiments'/f'{name}.json').read_text()))
            for stage in value['stages']:
                flags=dict(zip(stage['extra'][::2],stage['extra'][1::2]))
                config=json.loads((ROOT/flags['--config']).read_text())
                self.assertEqual(config['fixed_output_depth'],4 if flags['--ablation']=='B0' else 2)
                self.assertFalse(config['token_safety_guard'])
                self.assertFalse({'adaptive_depth','demand_admission','resource_admission','hetero_repair','htp_full','profile_only'} & config.keys())
    def test_reject_unsafe_and_duplicate_stages(self):
        base=json.loads((ROOT/'experiments/plk110_demo.json').read_text())
        for field,value in [('capacity',2048),('prompt_file','../other.txt')]:
            invalid=copy.deepcopy(base);invalid[field]=value
            with self.assertRaises(ValueError):suite['validate_manifest'](invalid)
        invalid=copy.deepcopy(base);invalid['stages'].append(invalid['stages'][0])
        with self.assertRaises(ValueError):suite['validate_manifest'](invalid)
        invalid=copy.deepcopy(base);invalid['stages'][0]['extra']+=['--config','../unsafe.json']
        with self.assertRaises(ValueError):suite['validate_manifest'](invalid)
    def test_no_false_pass_on_missing_or_overheated_admission(self):
        events=[{'event':'device_run','simulation':False},{'event':'device_summary','strict_pass':True}]
        with self.assertRaises(ValueError):suite['check_events'](events,'unit')
        events.append({'event':'device_admission','allowed':False,'thermal_status':0,'max_nsp':61,'battery':32,'skin':32,'mem_available':8*1024**3})
        with self.assertRaises(ValueError):suite['check_events'](events,'unit')

if __name__=='__main__':unittest.main()
