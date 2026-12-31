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
            for cfg in (n, l):
                self.assertEqual(cfg['reasoning_effort'], 'low')
                self.assertEqual(cfg['reasoning_budget_tokens'], 128)
            self.assertTrue(list(root.glob('run-*-native.sh')))
            self.assertTrue(list(root.glob('run-*-llamacpp.sh')))
            build.assert_called_once()
            fetch_engine.assert_called_once()


class TestMinicpm5MiniQ3Xxs(unittest.TestCase):
    """MINI-Q3-XXS (30.12.2026): our own 3-bit quant and its DSpark-Q2_K drafter, both from
    keinebenutzer/MiniCPM5-15B-A2.5B — a size that carries its own download repo and its own
    drafter table instead of the family defaults."""

    Q3 = "MiniCPM5-15B-A2.5B-MINI-Q3-XXS.gguf"
    DRAFT = "MiniCPM5-15B-A2.5B-DSpark-Q2_K.gguf"

    def test_pins(self):
        size, sha = setup.MINICPM5_FILES[self.Q3]
        self.assertGreater(size, 1e9)
        self.assertRegex(sha, r"^[0-9a-f]{64}$")
        self.assertEqual(setup.DF_MINICPM5_FILES[self.DRAFT],
                         (159265856, "48a3061e9c907353f5cdc024f8028f4f0831d4b6514cc90fa94b3f348c325e83"))
        self.assertRegex(setup.HF_REVISIONS["keinebenutzer/MiniCPM5-15B-A2.5B"], r"^[0-9a-f]{40}$")

    def test_model_entry(self):
        fam = setup.MINICPM5_FAMILIES["minicpm5"]
        entry = fam["models"]["MINI-Q3-XXS"]
        self.assertIn("/keinebenutzer/MiniCPM5-15B-A2.5B/resolve/", entry["hf"])
        self.assertEqual(entry["draft"]["file"], self.DRAFT)
        self.assertEqual(entry["draft"]["sha256"], setup.DF_MINICPM5_FILES)
        # the family defaults stay on the Q4_K_M drafter repo
        self.assertEqual(fam["draft"]["file"], "MiniCPM5-15B-A2.5B-DSpark-Q4_K_M.gguf")

    def test_interactive_size_menu_offers_the_quant(self):
        """2026-12-31: the interactive flow had no size menu at all (model silently defaulted to
        Q4_K_M) — MINI-Q3-XXS was only reachable through --model. The menu must list every size
        and a pick of it must reach the fetch with the size's own table."""
        fam = setup.MINICPM5_FAMILIES["minicpm5"]
        gguf_name = fam["file"].format(q="MINI-Q3-XXS")
        with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as stack:
            root = Path(td)
            folder = root / 'models'
            gpu = {'index': 0, 'vram_gb': 8, 'arch': 86}
            a = argparse.Namespace(yes=False, build=False, model=None, context=16384,
                                   kv='q4_0', drafter='dspark', minicpm_engine='llamacpp',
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
            calls = []
            def fake_fetch(_a, table, name, _folder, _own):
                calls.append((table, name))
                return _folder / name
            patch('minicpm5_fetch', side_effect=fake_fetch)
            asked = []
            def fake_ask(prompt, choices, default, yes):
                asked.append(prompt)
                return "3"                      # MINI-Q3-XXS is the third entry
            patch('ask', side_effect=fake_ask)
            stack.enter_context(mock.patch('gguf_reader.GGUFFile', return_value=mock.Mock(metadata={
                'general.architecture': mcp.ARCH, 'tokenizer.ggml.pre': mcp.FAMILY,
                'tokenizer.chat_template': '{{ messages }}', 'minicpm5_moe.context_length': 524288})))
            stack.enter_context(mock.patch.object(llama_engine, 'ensure', return_value=root / 'llama'))
            patch('engine_exe', return_value='/tmp/llama-wrapper')
            self.assertEqual(setup.install_minicpm5(a, 'minicpm5', gpu, False, False, 12, False, 11435, 32, None), 0)
        self.assertIn("Which size?", asked)
        self.assertIn(gguf_name, [name for _table, name in calls])

    def test_install_uses_own_repo_and_drafter(self):
        fam = setup.MINICPM5_FAMILIES["minicpm5"]
        gguf_name = fam["file"].format(q="MINI-Q3-XXS")
        with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as stack:
            root = Path(td)
            folder = root / 'models'
            gpu = {'index': 0, 'vram_gb': 8, 'arch': 86}
            a = argparse.Namespace(yes=True, build=False, model='MINI-Q3-XXS', context=16384,
                                   kv='q4_0', drafter='dspark', minicpm_engine='llamacpp',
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
            calls = []
            def fake_fetch(_a, table, name, _folder, _own):
                calls.append((table, name))
                return _folder / name
            patch('minicpm5_fetch', side_effect=fake_fetch)
            stack.enter_context(mock.patch('gguf_reader.GGUFFile', return_value=mock.Mock(metadata={
                'general.architecture': mcp.ARCH, 'tokenizer.ggml.pre': mcp.FAMILY,
                'tokenizer.chat_template': '{{ messages }}', 'minicpm5_moe.context_length': 524288})))
            stack.enter_context(mock.patch.object(llama_engine, 'ensure', return_value=root / 'llama'))
            patch('engine_exe', return_value='/tmp/llama-wrapper')
            self.assertEqual(setup.install_minicpm5(a, 'minicpm5', gpu, False, False, 12, False, 11435, 32, None), 0)
        tables = {name: table for table, name in calls}
        # the model came from the size's own repo, the drafter is the lighter Q2_K from the same repo
        self.assertIn(gguf_name, tables)
        self.assertEqual(tables[gguf_name]["hf"], fam["models"]["MINI-Q3-XXS"]["hf"])
        self.assertIn(self.DRAFT, tables)
        self.assertEqual(tables[self.DRAFT]["file"], self.DRAFT)
        self.assertIn("/keinebenutzer/MiniCPM5-15B-A2.5B/resolve/", tables[self.DRAFT]["hf"])
        # family defaults (Q4_K_M/Q8_0) keep their own drafter
        self.assertEqual(fam["draft"]["file"], "MiniCPM5-15B-A2.5B-DSpark-Q4_K_M.gguf")


if __name__ == '__main__':
    unittest.main()
