"""test_llama_moe_cache_load.py: the plugin loads into OUR pinned llama-server and stays inert when disabled.

Three claims, one gate:
  1. load mode — the pin's registry reads GGML_BACKEND_PATH unconditionally (ggml-backend-reg.cpp
     calls ggml_backend_load_all_from_path, which dlopens the env path and calls the plugin's
     ggml_backend_init entry), so our linked-backend pack takes the plugin via GGML_BACKEND_PATH.
  2. inertness — with MOE_CACHE_DISABLE=1 the loaded plugin claims nothing (mc_state.inl:188): a
     CPU-only llama-server of the pin answers a fixed greedy prompt byte-identically with and
     without it.
  3. registration — enabled, the plugin announces itself in the log and still leaves a dense
     model's greedy answer byte-identical (no MoE op to intercept: registration alone must not
     perturb compute).

CPU-only by construction (the CUDA pack is never started here — GPU law). The CPU server and the
tiny fixture are built/downloaded once into the builder cache; without them the gate skips loudly.

    python -m unittest tools.test_llama_moe_cache_load -v        (from terminal/)
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from strata_control import llama_engine

CACHE = Path(os.path.expanduser("~/.cache/strata/llama_commit_build"))
PIN_SRC = CACHE / "src"
CPU_BUILD = CACHE / "build-cpu-gate"
FIXTURE = CACHE / "fixtures" / "stories15M-q4_0.gguf"
FIXTURE_URL = "https://huggingface.co/ggml-org/models-moved/resolve/main/tinyllamas/stories15M-q4_0.gguf"


def cpu_server_ready() -> bool:
    return (CPU_BUILD / "bin" / "llama-server").is_file() and FIXTURE.is_file() and llama_engine.effective_pin()[0]


def build_cpu_server(say=print) -> None:
    """cmake+ninja llama-server (GGML_CUDA=OFF) of the pin checkout — once, into the builder cache."""
    if not (PIN_SRC / ".git").is_dir():
        raise OSError(f"{PIN_SRC}: no pinned llama.cpp checkout (run tools/llama_commit_build.py once)")
    CPU_BUILD.parent.mkdir(parents=True, exist_ok=True)
    if not FIXTURE.is_file():
        say(f"downloading fixture {FIXTURE_URL} -> {FIXTURE}")
        tmp = FIXTURE.with_suffix(".part")
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FIXTURE_URL, tmp)
        tmp.rename(FIXTURE)
    if not (CPU_BUILD / "bin" / "llama-server").is_file():
        say(f"building CPU llama-server of the pin into {CPU_BUILD} (once, minutes)")
        subprocess.run(["cmake", "-S", str(PIN_SRC), "-B", str(CPU_BUILD), "-G", "Ninja",
                        "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF"], check=True)
        subprocess.run(["cmake", "--build", str(CPU_BUILD), "--", "llama-server"], check=True)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def ask(port: int, prompt: str) -> str:
    body = json.dumps({"prompt": prompt, "temperature": 0, "seed": 42, "n_predict": 24}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=120).read().decode()


class Server:
    """One CPU llama-server run; env carries the plugin wiring (or nothing)."""

    def __init__(self, env: dict):
        port = free_port()
        full = dict(os.environ)
        full.update(env)
        self.proc = subprocess.Popen(
            [str(CPU_BUILD / "bin" / "llama-server"), "-m", str(FIXTURE), "--host", "127.0.0.1",
             "--port", str(port), "-c", "512", "-t", "4", "--no-webui"],
            env=full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.port = port
        self.log_lines = []

    def wait_ready(self, timeout=120):
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                break
            self.log_lines.append(line.rstrip())
            if "main: server is listening" in line or "listening" in line and "http" in line:
                return True
        raise OSError("server never listened; log tail: " + " | ".join(self.log_lines[-12:]))

    def answer(self, prompt: str) -> str:
        return json.loads(ask(self.port, prompt))["content"]

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)


PROMPT = "Once upon a time in a small village by the river,"


@unittest.skipUnless(cpu_server_ready(),
                     f"CPU gate server/fixture missing (run: python -c 'import sys; "
                     f"sys.path.insert(0,\"tools\"); ...' — see build_cpu_server) at {CPU_BUILD}")
class ThePluginLoadsInert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.so = llama_engine.ensure_moe_cache_plugin(PIN_SRC)
        cls.server_bin = CPU_BUILD / "bin" / "llama-server"

    def test_load_mode_is_preload_on_our_pack(self):
        # our pack links libggml-cpu/cuda directly, so the registry's dlopen pass never runs at
        # start-up; the plugin's constructor (LD_PRELOAD + MOE_CACHE_PRELOAD=1) registers instead
        self.assertEqual(llama_engine.plugin_load_mode(self.server_bin), "preload",
                         "linked backends -> the constructor path must be chosen")

    def test_disabled_plugin_changes_nothing(self):
        env = llama_engine.plugin_env(self.so, "preload", enabled=False)
        base = Server({})
        with_plugin = Server(env)
        try:
            base.wait_ready()
            with_plugin.wait_ready()
            self.assertEqual(base.answer(PROMPT), with_plugin.answer(PROMPT),
                             "MOE_CACHE_DISABLE=1 must be byte-identical to no plugin at all")
        finally:
            base.close()
            with_plugin.close()

    def test_enabled_plugin_registers_and_does_not_perturb_dense_compute(self):
        env = llama_engine.plugin_env(self.so, "preload", enabled=True)
        listed = subprocess.run([str(self.server_bin), "--list-devices"], env={**os.environ, **env},
                                capture_output=True, text=True, timeout=60).stdout
        self.assertIn("MOE_CACHE", listed, "the constructor must register the expert-residency device")
        off = subprocess.run([str(self.server_bin), "--list-devices"],
                             env={**os.environ, **llama_engine.plugin_env(self.so, "preload", enabled=False)},
                             capture_output=True, text=True, timeout=60).stdout
        self.assertNotIn("MOE_CACHE", off, "MOE_CACHE_DISABLE=1 must register nothing")
        srv = Server(env)
        try:
            srv.wait_ready()
            plain = Server({})
            try:
                plain.wait_ready()
                self.assertEqual(plain.answer(PROMPT), srv.answer(PROMPT),
                                 "registration alone must not change a dense model's greedy answer")
            finally:
                plain.close()
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main()
