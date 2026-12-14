"""serve/gpu_busy.py - the silent-slowdown guard: another engine on this card.

A second engine sharing one GPU makes the first one slow or unloadable, and nothing says so until the
answers crawl. This module lists the compute apps nvidia-smi sees on a given GPU, so serve can warn (or
refuse, on cards where two engines cannot coexist) at start instead of leaving the user with a mystery.
"""
import subprocess
from pathlib import Path


def _nvidia_smi(query, gpu=None):
    cmd = ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"]
    if gpu is not None:
        cmd.append(f"--id={gpu}")
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except Exception:
        return []
    if out.returncode != 0:
        return []
    return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]


def card_total_mib(gpu):
    rows = _nvidia_smi("gpu=index,memory.total", gpu)
    for row in rows:
        parts = [p.strip() for p in row.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            try:
                return int(float(parts[1]))
            except ValueError:
                return None
    return None


def gpu_processes(gpu, exclude_pids=()):
    """(pid, used_mib) of every compute app on this GPU, minus the excluded PIDs. Empty on non-NVIDIA."""
    excl = {int(p) for p in exclude_pids}
    uuid_rows = _nvidia_smi("gpu=index,uuid", gpu)
    uuid = None
    for row in uuid_rows:
        parts = [p.strip() for p in row.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            uuid = parts[1]
    apps = _nvidia_smi("compute-apps=pid,used_gpu_memory,gpu_uuid")
    found = []
    for row in apps:
        parts = [p.strip() for p in row.split(",")]
        if len(parts) < 3:
            continue
        pid_s, mib, app_uuid = parts[0], parts[1], parts[2]
        if not pid_s.isdigit():
            continue
        if uuid and app_uuid != uuid:
            continue
        pid = int(pid_s)
        if pid in excl:
            continue
        try:
            found.append((pid, int(float(mib))))
        except ValueError:
            found.append((pid, 0))
    return found


def _engine_like(pid):
    """True when the process behind a GPU compute app can be an inference engine.

    nvidia-smi lists every compute app, and a desktop process (the remote-desktop server on a laptop
    keeps ~120 MiB) is not one: counting it refused every start on a 4 GB card. A process whose name
    cannot be read stays counted - the gate must stay conservative for the case it was built for.
    """
    try:
        comm = Path(f"/proc/{pid}/comm").read_text().strip().lower()
    except Exception:
        return True
    if not comm:
        return True
    return comm.startswith(("llama", "strata", "gguf", "vllm", "python"))


def foreign_engine_processes(gpu, own_pids=()):
    """The compute apps on this GPU that are not ours - what serve must announce before the first answer crawls."""
    return [(pid, mib) for pid, mib in gpu_processes(gpu, exclude_pids=set(own_pids)) if _engine_like(pid)]
