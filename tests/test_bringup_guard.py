"""Pure process-classification tests; no SSH, ADB or Linux lock calls."""
from pathlib import Path
import runpy
import unittest

guard = runpy.run_path(str(Path(__file__).resolve().parents[1]/'tools/plk110_bringup.py'))


class GuardTests(unittest.TestCase):
    def test_authorized_exact_oem_exception(self):
        guard['foreign']('PID PPID ARGS\n88 1 com.oplus.statistics.rom:infer1\n')
        for name in ['com.oplus.statistics.rom:infer2', 'com.oplus.statistics.rom:infer1 qwen',
                     'prefix.com.oplus.statistics.rom:infer1', 'com.oplus.statistics.rom:infer1.extra']:
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                guard['foreign']('PID PPID ARGS\n88 1 '+name+'\n')

    def test_foreign_process_patterns(self):
        for name in ['llama', 'ouro', 'htp', 'heteroloop', 'bench', 'infer', 'legato', 'qwen']:
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                guard['foreign']('PID PPID ARGS\n88 1 '+name+'\n', '42', True)

    def test_verified_owned_helper_only(self):
        child = 'PID PPID ARGS\n43 42 [heteroloop_andr]\n'
        guard['foreign'](child, '42', True)
        with self.assertRaises(RuntimeError):
            guard['foreign'](child, '42', False)
        with self.assertRaises(RuntimeError):
            guard['foreign'](child, None, False)
        with self.assertRaises(RuntimeError):
            guard['foreign']('PID PPID ARGS\n43 99 [heteroloop_andr]\n', '42', True)
        with self.assertRaises(RuntimeError):
            guard['foreign']('PID PPID ARGS\n43 42 qwen-infer\n', '42', True)

    def test_legacy_and_owned_main(self):
        guard['foreign']('PID ARGS\n42 ./heteroloop_android_cli\n', '42')
        guard['foreign']('PID PPID ARGS\n42 1 ./heteroloop_android_cli\n43 42 dumpsys thermalservice\n', '42', True)

    def test_inclusive_thermal_limits_and_unknown(self):
        record = dict(thermal_status=1, mem_available_kib=8000000, battery=40.5, skin=43., max_nsp=60.)
        self.assertTrue(guard['safe'](record))
        for key in ['battery', 'skin', 'max_nsp']:
            self.assertFalse(guard['safe'](dict(record, **{key: record[key]+0.001})))
            self.assertFalse(guard['safe'](dict(record, **{key: None})))


if __name__ == '__main__':
    unittest.main()
