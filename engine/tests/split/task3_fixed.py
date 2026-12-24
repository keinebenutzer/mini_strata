# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""task3_fixed.gguf: the fixed file for the byte-identity regression (deterministic seed)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "engine/tests/split")
from lora_synth import GG_STRING, gguf_bytes, q8_blocks

rng = np.random.default_rng(1234)
meta = [("general.architecture", GG_STRING, "qwen4exp")]
tensors = [
    ("blk.0.attn_q.weight", [256, 2], 8, q8_blocks(rng.normal(0, .3, 512).astype("<f4"))),
    ("blk.0.attn_k.weight", [256, 2], 1, rng.normal(0, .3, 512).astype("<f2").tobytes()),
    ("blk.0.ssm_alpha.weight", [256, 2], 0, rng.normal(0, .3, 512).astype("<f4").tobytes()),
    ("blk.0.ffn_up_exps.weight", [256, 2, 1], 12, bytes(rng.integers(0, 256, 288, dtype=np.uint8))),
]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("task3_fixed.gguf")
out.write_bytes(gguf_bytes(meta, tensors))
print("fixed file:", out, out.stat().st_size, "bytes")
