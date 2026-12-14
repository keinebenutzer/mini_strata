# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""serve/gpu_busy.py: only inference engines may trip the "another engine on this GPU" refusal.

The gate was built for a second llama.cpp/Strata engine on a small card. nvidia-smi lists every
compute app, and on the 4 GB laptop the remote-desktop server (rustdesk) keeps ~120 MiB for the
whole session - the gate refused every start while the user was simply connected. A desktop process
is not an engine; an unreadable process name stays counted.
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import gpu_busy


class EngineLike(unittest.TestCase):
    def test_a_desktop_process_is_not_an_engine(self):
        desktop = subprocess.Popen(["sleep", "30"])
        try:
            self.assertFalse(gpu_busy._engine_like(desktop.pid))       # comm: sleep
        finally:
            desktop.kill()
            desktop.wait()

    def test_an_engine_and_an_unknown_process_stay_counted(self):
        self.assertTrue(gpu_busy._engine_like(os.getpid()))            # comm: python
        self.assertTrue(gpu_busy._engine_like(999999))                 # unreadable -> conservative

    def test_foreign_list_keeps_the_engine_and_drops_the_desktop(self):
        engine, desktop = os.getpid(), subprocess.Popen(["sleep", "30"]).pid
        rows = [f"{engine}, 3600, UUID-1", f"{desktop}, 120, UUID-1"]

        def fake(query, gpu=None):
            if query == "gpu=index,uuid":
                return ["0, UUID-1"]
            if query == "compute-apps=pid,used_gpu_memory,gpu_uuid":
                return rows
            return []

        real, gpu_busy._nvidia_smi = gpu_busy._nvidia_smi, fake
        try:
            self.assertEqual(gpu_busy.foreign_engine_processes(0), [(engine, 3600)])
            self.assertEqual(gpu_busy.foreign_engine_processes(0, own_pids={engine}), [])
        finally:
            gpu_busy._nvidia_smi = real


if __name__ == "__main__":
    unittest.main()
