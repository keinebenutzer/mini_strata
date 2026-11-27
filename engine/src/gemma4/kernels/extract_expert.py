# /// script
# requires-python = ">=3.12"
# dependencies = ["gguf", "numpy"]
# ///
# Welle 4a: holt EINE Expertenscheibe (blk.0, Experte 0) aus dem GGUF und schreibt
# die festen Testvektoren x[2816] / h[704] - CPU- und GPU-Haeness lesen dieselben Dateien.
import json, os
import numpy as np
from gguf import GGUFReader

MODEL = "/workspace/hermes/gemma-4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf"
OUT = "/work/hermes/home/.hermes/cache/scratch/gemma4k"
os.makedirs(OUT, exist_ok=True)

r = GGUFReader(MODEL)
T = {t.name: t for t in r.tensors}
gu = T["blk.0.ffn_gate_up_exps.weight"]
dn = T["blk.0.ffn_down_exps.weight"]
gu_type, dn_type = int(gu.tensor_type), int(dn.tensor_type)
gu_shape = [int(x) for x in gu.shape]      # [2816, 1408, 128]
dn_shape = [int(x) for x in dn.shape]      # [704, 2816, 128]
n_expert = gu_shape[2]
gu_slice = gu.n_bytes // n_expert
dn_slice = dn.n_bytes // n_expert
print("gate_up:", gu_type, gu_shape, "n_bytes", gu.n_bytes, "slice", gu_slice, "offset", gu.data_offset)
print("down   :", dn_type, dn_shape, "n_bytes", dn.n_bytes, "slice", dn_slice, "offset", dn.data_offset)

# Scheibe 0 (Experte 0 = erste ne1*ne0-Zeilen) direkt aus der Datei
with open(MODEL, "rb") as f:
    f.seek(gu.data_offset); gu0 = f.read(gu_slice)
    f.seek(dn.data_offset); dn0 = f.read(dn_slice)
assert len(gu0) == gu_slice and len(dn0) == dn_slice
open(os.path.join(OUT, "gu_e0.bin"), "wb").write(gu0)
open(os.path.join(OUT, "dn_e0.bin"), "wb").write(dn0)

# feste, geseedete Testvektoren
rng = np.random.default_rng(20261126)
x = (rng.standard_normal(2816) * 0.5).astype(np.float32)
h = (rng.standard_normal(704) * 0.7).astype(np.float32)
x.tofile(os.path.join(OUT, "x2816.bin"))
h.tofile(os.path.join(OUT, "h704.bin"))

json.dump(dict(model=MODEL, gu_type=gu_type, dn_type=dn_type, gu_shape=gu_shape, dn_shape=dn_shape,
               gu_slice=gu_slice, dn_slice=dn_slice, gu_offset=int(gu.data_offset), dn_offset=int(dn.data_offset)),
          open(os.path.join(OUT, "expert0.json"), "w"), indent=1)
print("geschrieben nach", OUT)
