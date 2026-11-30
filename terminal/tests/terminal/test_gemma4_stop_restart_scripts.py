"""stop-<model>.sh and restart-<model>.sh for an installation with an engine path of its own
(setup.write_stop_restart_scripts, called by install_own_path: Qwen3.6, Ornith, Gemma-4).

What is pinned here: the two files are written next to the run script and are executable; they carry THIS
installation's config path and its port; the stop's hit list is exactly that pair, so a server of another
installation - another config, another port, a productive engine on the same PC - is not matched; the stop
is idempotent (nothing running: it says so and ends 0); the restart goes through the stop and the run
script the install already has and downloads or builds nothing.  No engine runs, no card is opened, no
real process is killed (the hit list is checked against command-line texts, the idempotency test runs the
script while nothing of this install exists).

    python -m unittest tests/terminal/test_gemma4_stop_restart_scripts
"""

from __future__ import annotations

import inspect
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import setup

MODEL = "gemma4-Q2_K_L"
PORT = 8833                                            # the port the Gemma-4 real test (Welle 8b) used
CFG_NAME = "strata-gemma4-q2_k_l.json"
STOP_NAME = "stop-gemma4-q2_k_l.sh"
RESTART_NAME = "restart-gemma4-q2_k_l.sh"


def write_scripts(folder: Path, port: int = PORT, model: str = MODEL):
    """run / stop / restart of one install, written into a temp folder (setup.home pointed at it)."""
    cfg = folder / CFG_NAME
    run = folder / f"run-{model.lower()}.sh"
    run.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    with mock.patch.object(setup, "home", return_value=folder):
        run_script = setup.write_run_script(model, cfg, port)
        stop, restart = setup.write_stop_restart_scripts(model, cfg, port, run_script)
    assert stop is not None and restart is not None
    return cfg, run_script, stop, restart


def code_lines(script: Path) -> str:
    """what the script actually runs: its lines without the comments."""
    return "\n".join(l for l in script.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("#"))


def match_line(script: Path) -> str:
    """the MATCH="..." line the generated stop script selects its server with."""
    got = re.search(r'^MATCH="(.*)"$', script.read_text(encoding="utf-8"), re.M)
    assert got, f"no MATCH line in {script.name}"
    return got.group(1)


class ScriptsWritten(unittest.TestCase):
    def test_both_files_land_next_to_the_run_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cfg, run, stop, restart = write_scripts(Path(tmp))
            self.assertEqual([p.name for p in sorted(Path(tmp).glob("*.sh"))],
                             [RESTART_NAME, run.name, STOP_NAME])

    def test_the_names_follow_the_model_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cfg, _run, stop, restart = write_scripts(Path(tmp))
            self.assertEqual(stop.name, STOP_NAME)
            self.assertEqual(restart.name, RESTART_NAME)

    def test_both_are_executable(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cfg, _run, stop, restart = write_scripts(Path(tmp))
            for p in (stop, restart):
                self.assertTrue(p.stat().st_mode & 0o111, p.name)

    def test_both_are_ascii_only_and_start_with_set_e(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cfg, _run, stop, restart = write_scripts(Path(tmp))
            for p in (stop, restart):
                text = p.read_text(encoding="utf-8")
                text.encode("ascii")                                    # raises for anything beyond ASCII
                self.assertTrue(text.startswith("#!/bin/sh\n"), p.name)
                self.assertIn("set -e", text, p.name)

    def test_never_kill_9_and_no_global_pkill(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cfg, _run, stop, restart = write_scripts(Path(tmp))
            for p in (stop, restart):
                code = code_lines(p)
                self.assertNotIn("kill -9", code, p.name)
                self.assertNotIn("pkill", code, p.name)

    def test_the_scripts_carry_this_installation_s_config_and_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _run, stop, restart = write_scripts(Path(tmp))
            for p in (stop, restart):
                text = p.read_text(encoding="utf-8")
                self.assertIn(f'CONFIG="{cfg}"', text, p.name)
                self.assertIn(f'PORT="{PORT}"', text, p.name)


class StopHitList(unittest.TestCase):
    """The stop's server is named by config AND port, in the form setup starts it with
    (setup._start / run-<model>.sh): <python> .../serve/server.py --engine strata --config <cfg> --port <port>."""

    def own_cmdline(self, cfg: Path) -> str:
        return (f"/venv/bin/python /install/terminal/serve/server.py --engine strata "
                f"--config {cfg} --port {PORT} --open")

    def test_the_match_is_the_pair_config_plus_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _run, stop, _restart = write_scripts(Path(tmp))
            m = match_line(stop)
            self.assertIn("--config", m)
            self.assertIn("--port", m)
            self.assertIn(str(cfg), m)
            self.assertIn(str(PORT), m)
            self.assertGreater(len(m), len("serve/server.py"))          # not a global server pattern

    def test_this_installation_s_server_is_in_the_hit_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _run, stop, _restart = write_scripts(Path(tmp))
            self.assertIn(match_line(stop), self.own_cmdline(cfg))

    def test_foreign_servers_are_not_in_the_hit_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _run, stop, _restart = write_scripts(Path(tmp))
            m = match_line(stop)
            foreign = {
                # same port, another config (another install on the same PC)
                "other config, same port": "/venv/bin/python /other/serve/server.py --engine strata "
                                           "--config /other/strata-inkling-2-mini.json --port 8833",
                # same config name, another port (the same model installed twice)
                "same config, other port": "/venv/bin/python /install/terminal/serve/server.py --engine strata "
                                           f"--config {cfg} --port 11435",
                # the productive engine of the PC (klapp / 8gb)
                "productive engine": "/venv/bin/python /home/pott/Strata/terminal/serve/server.py --engine strata "
                                    "--config /home/pott/Machen/Strata-data/strata-coder-iq1_m.json --port 11435",
                # a config file whose name only starts with ours
                "config name prefix": "/venv/bin/python /install/terminal/serve/server.py --engine strata "
                                      f"--config {cfg}.bak --port {PORT}",
                # llama.cpp / another engine program
                "other engine": "/usr/local/bin/llama-server --model /models/gemma4.gguf --port 8833",
                # the stop script's own command line
                "itself": f"/bin/sh {cfg.parent / STOP_NAME}",
                # the restart script's own command line
                "the restart": f"/bin/sh {cfg.parent / RESTART_NAME}",
            }
            for why, cmdline in foreign.items():
                self.assertNotIn(m, cmdline, why)

    def test_the_stop_waits_and_reports_the_port_instead_of_forcing(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cfg, _run, stop, _restart = write_scripts(Path(tmp))
            text = stop.read_text(encoding="utf-8")
            self.assertIn("kill -TERM", text)
            self.assertIn("ss -ltn", text)
            self.assertIn("netstat -ltn", text)
            self.assertIn("is free", text)


class StopIsIdempotent(unittest.TestCase):
    def test_running_it_when_nothing_runs_ends_0_and_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cfg, _run, stop, _restart = write_scripts(Path(tmp))
            got = subprocess.run(["/bin/sh", str(stop)], capture_output=True, text=True, timeout=90)
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            self.assertIn("nothing to stop", got.stdout)

    def test_the_restart_refuses_to_start_when_the_stop_reports_a_server_that_will_not_end(self):
        # set -e in front of the stop call: a stop that ends 1 (server still running) never starts a second
        # server on the same port
        with tempfile.TemporaryDirectory() as tmp:
            _cfg, _run, _stop, restart = write_scripts(Path(tmp))
            text = restart.read_text(encoding="utf-8")
            self.assertIn("set -e", text)
            self.assertLess(text.index(f'"$HERE/{STOP_NAME}"'), text.index(f'exec "$HERE/run-{MODEL.lower()}.sh"'))


class RestartUsesWhatTheInstallAlreadyHas(unittest.TestCase):
    def test_it_calls_the_stop_of_this_install_and_execs_its_run_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cfg, run, _stop, restart = write_scripts(Path(tmp))
            text = restart.read_text(encoding="utf-8")
            self.assertIn(f'"$HERE/{STOP_NAME}"', text)
            self.assertIn(f'exec "$HERE/{run.name}"', text)

    def test_it_downloads_and_builds_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cfg, _run, _stop, restart = write_scripts(Path(tmp))
            code = code_lines(restart)
            for word in ("download", "huggingface", "cmake", "--build", "setup.sh", "nvcc"):
                self.assertNotIn(word, code, word)

    def test_it_names_the_port_and_the_config_it_starts_with(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cfg, _run, _stop, restart = write_scripts(Path(tmp))
            self.assertIn(f"port $PORT (API http://127.0.0.1:$PORT/v1)", restart.read_text(encoding="utf-8"))


class WiredIntoTheOwnPathInstall(unittest.TestCase):
    def test_install_own_path_writes_both_scripts_after_the_run_script(self):
        src = inspect.getsource(setup.install_own_path)
        self.assertIn("write_stop_restart_scripts(tag, cfg_path, port, script)", src)
        self.assertLess(src.index("write_run_script(tag, cfg_path, port"),
                        src.index("write_stop_restart_scripts(tag, cfg_path, port"))
        self.assertIn("stop script:", src)
        self.assertIn("restart script:", src)

    def test_the_other_install_paths_are_untouched(self):
        for name in ("install_inkling2", "install_hy4_flash"):
            fn = getattr(setup, name, None)
            if fn is None:
                continue
            self.assertNotIn("write_stop_restart_scripts", inspect.getsource(fn), name)

    def test_windows_installs_keep_their_run_bat_and_get_no_sh_scripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = folder / CFG_NAME
            run = folder / f"run-{MODEL.lower()}.bat"
            with mock.patch.object(setup, "WIN", True), mock.patch.object(setup, "home", return_value=folder):
                self.assertEqual(setup.write_stop_restart_scripts(MODEL, cfg, PORT, run), (None, None))
            self.assertEqual(list(folder.glob("*.sh")), [])


if __name__ == "__main__":
    unittest.main()
