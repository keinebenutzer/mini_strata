"""Source setup contract: independent engine choices, shared models, native arguments."""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup
from strata_control import minicpm5_family as mcp, llama_engine, user_args


class MiniCPMSetup(unittest.TestCase):
    def test_choice(self):
        a = argparse.Namespace(yes=False, build=False, minicpm_engine=None)
        with mock.patch.object(setup, 'minicpm5_native_available', return_value=True):
            for choice, expected in [('1', 'native'), ('2', 'llamacpp')]:
                with mock.patch.object(setup, 'ask', return_value=choice):
                    self.assertEqual(setup.minicpm5_engine_choice(a, {}), expected)
            a.minicpm_engine = 'native'
            self.assertEqual(setup.minicpm5_engine_choice(a, {}), 'native')
            a.minicpm_engine = 'llamacpp'
            self.assertEqual(setup.minicpm5_engine_choice(a, {}), 'llamacpp')

    def test_hardware_defaults(self):
        for gb, arch in [(4, 86), (16, 86), (24, 89), (8, 75)]:
            d = mcp.defaults({'vram_gb': gb, 'arch': arch}, 16, [8])
            self.assertEqual(d['expert_cache_mib'], gb * 1024)
            self.assertEqual(d['threads'], 8)
            self.assertEqual(d['tc_min_rows'], 4 if arch >= 80 else 0)

    def test_native_overrides(self):
        args = mcp.make_args('/tmp/model.gguf', draft='/tmp/draft.gguf')
        cfg = {'arch': mcp.ARCH, 'args': list(args)}
        user_args.stamp(cfg, ['--threads', '4'])
        result = mcp.launch_args(cfg)
        self.assertEqual(result[:2], ['--native', '/tmp/model.gguf'])
        self.assertEqual(result[result.index('--threads') + 1], '4')
        cfg['user_args'] = ['--native', '/tmp/other.gguf']
        with self.assertRaises(ValueError):
            mcp.launch_args(cfg)

    def test_clean_draft_disabled(self):
        cfg = {'args': mcp.make_args('/tmp/model.gguf', draft='/tmp/draft.gguf')}
        user_args.stamp(cfg, ['--draft-max', '2', '--threads', '4', '--moe-cache-mib', '99'])
        dropped = mcp.clean_setup_args(cfg, mcp.make_args('/tmp/model.gguf'))
        self.assertNotIn('--draft-max', cfg['args'])
        self.assertNotIn('--moe-cache-mib', cfg['args'])
        self.assertIn('--draft-max', dropped)
        self.assertEqual(cfg['args'][cfg['args'].index('--threads') + 1], '4')

    def test_install_both(self):
        with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as stack:
            root = Path(td)
            folder = root / 'models'
            gpu = {'index': 2, 'vram_gb': 8, 'arch': 86}
            a = argparse.Namespace(yes=True, build=False, model='Q4_K_M', context=65536,
                                   kv='q4_0', drafter='dspark', minicpm_engine='native',
                                   models_dir=None, gguf_dir=None, custom_label=None,
                                   host=None, api_key=None, browser=False, no_start=True,
                                   parallel=1, replicas=1, vram_reserve_mib=None)
            def patch(name, **kwargs):
                return stack.enter_context(mock.patch.object(setup, name, **kwargs))
            patch('home', return_value=root)
            patch('CONTROL', new=False)
            patch('SHAPE_ENGINE', new={})
            patch('minicpm5_folder', return_value=folder)
            patch('minicpm5_native_available', return_value=True)
            patch('minicpm5_have', return_value=True)
            patch('free_gb', return_value=100)
            patch('pip_install')
            patch('run')
            patch('data_folder_for', return_value=(root / 'data', []))
            patch('cpu_core_layout', return_value=(16, [8]))
            patch('minicpm5_fetch', side_effect=lambda a, table, name, folder, own: folder / name)
            build = patch('build_minicpm5_native', return_value=(root / 'engine' / mcp.BINARY, [], 12))
            stack.enter_context(mock.patch('gguf_reader.GGUFFile', return_value=mock.Mock(metadata={
                'general.architecture': mcp.ARCH, 'tokenizer.ggml.pre': mcp.FAMILY,
                'tokenizer.chat_template': '{{ messages }}', 'minicpm5_moe.context_length': 524288})))
            fetch_engine = stack.enter_context(mock.patch.object(llama_engine, 'ensure', return_value=root / 'llama'))
            patch('engine_exe', return_value='/tmp/llama-wrapper')
            for selected in ('native', 'llamacpp'):
                a.minicpm_engine = selected
                self.assertEqual(setup.install_minicpm5(a, 'minicpm5', gpu, False, False, 12, False, 11435, 32, None), 0)
            native_path, = root.glob('strata-*-native.json')
            llama_path, = root.glob('strata-*-llamacpp.json')
            n, l = [json.loads(p.read_text()) for p in (native_path, llama_path)]
            self.assertEqual(n['args'][:1], ['--native'])
            self.assertEqual(l['args'][:1], ['--model'])
            self.assertEqual(n['args'][1], l['args'][1])
            self.assertEqual(n['args'][n['args'].index('--draft') + 1], l['args'][l['args'].index('--draft-model') + 1])
            self.assertEqual(n['gpu'], 2)
            self.assertEqual(n['args'][n['args'].index('--gpu-device') + 1], '0')
            self.assertEqual(n['args'][n['args'].index('--max-context') + 1], '65536')
            self.assertTrue(list(root.glob('run-*-native.sh')))
            self.assertTrue(list(root.glob('run-*-llamacpp.sh')))
            build.assert_called_once()
            fetch_engine.assert_called_once()


if __name__ == '__main__':
    unittest.main()
