"""lora_peft_to_gguf contract (CPU only, no GPU, no model download).

A synthetic HF PEFT adapter goes in, a GGUF adapter comes out, and the file is read
back and asserted: the KV the engine's validate_adapter demands (general.type=adapter,
adapter.type=lora, adapter.lora.alpha>0, general.architecture = the TARGET arch), the
fused tensor names, the dimension order (lora_a ne={n_in, rank}, lora_b ne={rank, n_out}
carrying HF lora_A [rank,n_in] / lora_B [n_out,rank] bytes unchanged), and every loud
stop: unmapped module, frozen target, a lone half, non-F32 dtype, missing alpha.
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lora_peft_to_gguf as conv


def write_peft(dirpath: Path, tensors: dict[str, tuple[list[int], np.ndarray]],
               alpha: float | None = 32.0) -> None:
    """Minimal adapter_model.safetensors (+ adapter_config.json when alpha is given)."""
    dirpath.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    header: dict[str, dict] = {}
    for name, (shape, arr) in tensors.items():
        start, end = len(blob), len(blob) + arr.nbytes
        blob += arr.tobytes()
        pad = (-len(blob)) % 8
        blob += b"\0" * pad
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, end]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode()
    hdr_bytes += b" " * ((-len(hdr_bytes)) % 8)   # safetensors pads the header with spaces
    with open(dirpath / "adapter_model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(bytes(blob))
    if alpha is not None:
        (dirpath / "adapter_config.json").write_text(json.dumps({"lora_alpha": alpha}))


def read_gguf(path: Path) -> tuple[dict, list[tuple[str, list[int], int, int]], int]:
    """Return (KV map, [(name, dims, ggml_type, offset)], data_section_start).
    Offsets are relative to the data section - the GGUF convention the engine uses."""
    data = path.read_bytes()
    assert data[:4] == b"GGUF", "not a GGUF file"
    version, n_tensors, n_kv = struct.unpack("<IQQ", data[4:24])
    assert version == 3
    pos = 24

    def string() -> str:
        nonlocal pos
        (n,) = struct.unpack("<Q", data[pos:pos + 8]); pos += 8
        s = data[pos:pos + n].decode(); pos += n
        return s

    kv: dict[str, object] = {}
    for _ in range(n_kv):
        key = string()
        (gg_type,) = struct.unpack("<I", data[pos:pos + 4]); pos += 4
        if gg_type == conv.META_STRING:
            kv[key] = string()
        elif gg_type == conv.META_F32:
            (v,) = struct.unpack("<f", data[pos:pos + 4]); pos += 4
            kv[key] = v
        else:
            raise AssertionError(f"unexpected KV type {gg_type} for {key}")
    tensors = []
    for _ in range(n_tensors):
        name = string()
        (nd,) = struct.unpack("<I", data[pos:pos + 4]); pos += 4
        dims = [struct.unpack("<Q", data[pos + 8 * i: pos + 8 * (i + 1)])[0] for i in range(nd)]
        pos += 8 * nd
        (gg_type, off) = struct.unpack("<IQ", data[pos:pos + 12]); pos += 12
        tensors.append((name, dims, gg_type, off))
    return kv, tensors, pos + ((-pos) % conv.ALIGN)


def linear_attn_tensors(layers=(0, 3), rank=4, n_in=6, n_out=8) -> dict:
    """The four qwen36 linear-attention modules, HF PEFT naming and shapes."""
    out: dict[str, tuple[list[int], np.ndarray]] = {}
    for lay in layers:
        for module in ("in_proj_z", "out_proj", "in_proj_a", "in_proj_b"):
            a = np.arange(rank * n_in, dtype=np.float32).reshape(rank, n_in) + lay
            b = np.arange(n_out * rank, dtype=np.float32).reshape(n_out, rank) - lay
            pre = f"base_model.model.model.language_model.layers.{lay}.linear_attn.{module}"
            out[f"{pre}.lora_A.weight"] = ([rank, n_in], a)
            out[f"{pre}.lora_B.weight"] = ([n_out, rank], b)
    return out


class HappyPath(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src = self.root / "hf"
        self.out = self.root / "adapter.gguf"

    def tearDown(self):
        self.tmp.cleanup()

    def test_kv_and_names_and_dims(self):
        tensors = linear_attn_tensors(layers=(0, 3))
        write_peft(self.src, tensors, alpha=32.0)
        report = conv.convert(self.src, self.out, "qwen35moe", None, None, False)
        self.assertEqual(report["tensors"], 16)
        self.assertEqual(report["pairs"], 8)
        self.assertEqual(report["layers"], 2)
        self.assertEqual(report["rank"], 4)
        self.assertEqual(report["alpha"], 32.0)

        kv, got, _ds = read_gguf(self.out)
        self.assertEqual(kv["general.type"], "adapter")
        self.assertEqual(kv["adapter.type"], "lora")
        self.assertEqual(kv["general.architecture"], "qwen35moe")
        self.assertAlmostEqual(kv["adapter.lora.alpha"], 32.0)
        names = {name for name, _dims, _t, _o in got}
        for lay in (0, 3):
            for target in ("attn_gate", "ssm_out", "ssm_alpha", "ssm_beta"):
                self.assertIn(f"blk.{lay}.{target}.weight.lora_a", names)
                self.assertIn(f"blk.{lay}.{target}.weight.lora_b", names)
        # dimension order: lora_a ne={n_in, rank}, lora_b ne={rank, n_out}; tensor type = ggml F32 (0)
        for name, dims, gg_type, _off in got:
            self.assertEqual(gg_type, conv.TENSOR_F32,
                             f"{name}: tensor type must be ggml F32=0, not a metadata id")
            if name.endswith(".lora_a"):
                self.assertEqual(dims, [6, 4])
            else:
                self.assertEqual(dims, [4, 8])

    def test_bytes_survive_unchanged(self):
        # the whole point of the dimension trick: HF bytes go in unchanged, only ne= differs
        tensors = linear_attn_tensors(layers=(0,))
        write_peft(self.src, tensors, alpha=16.0)
        conv.convert(self.src, self.out, "qwen35moe", None, None, False)
        data = self.out.read_bytes()
        _kv, got, data_start = read_gguf(self.out)
        pre = "base_model.model.model.language_model.layers.0."
        for name, dims, _t, off in got:
            target, half = name[len("blk.0."):].split(".weight.lora_")
            module = {v: k for k, v in conv.MODULE_MAPS["qwen35moe"].items()}[target]  # 'linear_attn.in_proj_z'
            src_key = f"{pre}{module}.lora_{'A' if half == 'a' else 'B'}.weight"
            n = int(np.prod(dims))
            vec = np.frombuffer(data[data_start + off: data_start + off + 4 * n], dtype=np.float32)
            self.assertEqual(n, tensors[src_key][0][0] * tensors[src_key][0][1])
            self.assertTrue(np.array_equal(vec, tensors[src_key][1].reshape(-1)),
                            f"{name}: bytes changed during conversion")

    def test_alpha_override_without_config(self):
        tensors = linear_attn_tensors(layers=(0,))
        write_peft(self.src, tensors, alpha=None)
        with self.assertRaises(conv.AdapterError):
            conv.convert(self.src, self.out, "qwen35moe", None, None, False)
        report = conv.convert(self.src, self.out, "qwen35moe", 8.0, None, False)
        self.assertEqual(report["alpha"], 8.0)


class LoudStops(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src = self.root / "hf"
        self.out = self.root / "adapter.gguf"

    def tearDown(self):
        self.tmp.cleanup()

    def test_unmapped_module_stops_and_names_it(self):
        tensors = linear_attn_tensors(layers=(0,))
        tensors["base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight"] = \
            ([4, 6], np.zeros(24, dtype=np.float32))
        tensors["base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight"] = \
            ([8, 4], np.zeros(32, dtype=np.float32))
        write_peft(self.src, tensors)
        with self.assertRaises(conv.AdapterError) as cm:
            conv.convert(self.src, self.out, "qwen35moe", None, None, False)
        self.assertIn("self_attn.q_proj", str(cm.exception))

    def test_skip_unmapped_is_loud_but_converts_the_subset(self):
        tensors = linear_attn_tensors(layers=(0,))
        tensors["base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight"] = \
            ([4, 6], np.zeros(24, dtype=np.float32))
        tensors["base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight"] = \
            ([8, 4], np.zeros(32, dtype=np.float32))
        write_peft(self.src, tensors)
        report = conv.convert(self.src, self.out, "qwen35moe", None, None, True)
        self.assertEqual(report["tensors"], 8)
        self.assertTrue(any("self_attn.q_proj" in s for s in report["skipped_unmapped"]))

    def test_frozen_target_refused(self):
        tensors = linear_attn_tensors(layers=(0,))
        for module in ("token_embd", "output"):
            tensors[f"base_model.model.model.{module}.lora_A.weight"] = ([4, 6], np.zeros(24, dtype=np.float32))
            tensors[f"base_model.model.model.{module}.lora_B.weight"] = ([8, 4], np.zeros(32, dtype=np.float32))
        write_peft(self.src, tensors)
        with self.assertRaises(conv.AdapterError) as cm:
            conv.convert(self.src, self.out, "qwen35moe", None, None, True)
        self.assertIn("frozen", str(cm.exception).lower())

    def test_lone_half_refused(self):
        tensors = linear_attn_tensors(layers=(0,))
        del tensors["base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_B.weight"]
        write_peft(self.src, tensors)
        with self.assertRaises(conv.AdapterError) as cm:
            conv.convert(self.src, self.out, "qwen35moe", None, None, True)
        self.assertIn("half", str(cm.exception))

    def test_non_f32_refused(self):
        tensors = linear_attn_tensors(layers=(0,))
        write_peft(self.src, tensors)
        # rewrite one tensor's declared dtype without touching the file structure
        st = self.src / "adapter_model.safetensors"
        (hlen,) = struct.unpack("<Q", st.read_bytes()[:8])
        raw = st.read_bytes()
        header = json.loads(raw[8:8 + hlen])
        key = next(k for k in header if k.endswith(".lora_A.weight"))
        header[key]["dtype"] = "BF16"
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode()
        hdr_bytes += b"\0" * ((-len(hdr_bytes)) % 8)
        st.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + raw[8 + hlen:])
        with self.assertRaises(conv.AdapterError) as cm:
            conv.convert(self.src, self.out, "qwen35moe", None, None, False)
        self.assertIn("F32", str(cm.exception))

    def test_unknown_arch_stops(self):
        write_peft(self.src, linear_attn_tensors(layers=(0,)))
        with self.assertRaises(conv.AdapterError) as cm:
            conv.convert(self.src, self.out, "llama", None, None, False)
        self.assertIn("qwen35moe", str(cm.exception))


class Naming(unittest.TestCase):
    def test_real_peft_prefix_parses(self):
        got = conv.parse_peft_key(
            "base_model.model.model.language_model.layers.11.linear_attn.in_proj_z.lora_A.weight")
        self.assertEqual(got, (11, "linear_attn.in_proj_z", "A"))

    def test_key_without_layer_marker_is_unmapped(self):
        self.assertIsNone(conv.parse_peft_key("base_model.model.lm_head.lora_A.weight"))


class Qwen4expGeometry(unittest.TestCase):
    """The qwen4exp map is pinned to a real GGUF header, not to prose.

    tools/data/qwen4exp_geometry.json was probed (terminal/tools/gguf_arch_probe.py
    --summarize) from the pinned Qwen4-MINI IQ2_XXS quant - the very file the qwen4
    LoRA run loads.  Every mapped target must exist in that header AND its stored
    type must have a fold dequantizer (the case list of
    engine/include/strata/artifact/gguf_reader.hpp::lora_dequantize_source); a map
    entry pointing at a missing module or an undequantizable type is a bug in the
    map, and the fold would refuse it at load with 'no dequantizer for ggml type N'.
    """

    FIXTURE = Path(__file__).resolve().parent / "data" / "qwen4exp_geometry.json"
    DEQUANT_TYPES = {0, 1, 30, 8, 2, 42, 20, 23, 12, 13, 14}   # lora_dequantize_source cases

    @classmethod
    def setUpClass(cls):
        cls.geom = json.loads(cls.FIXTURE.read_text())

    def test_fixture_is_the_pinned_qwen4_model(self):
        self.assertEqual(self.geom["architecture"], "qwen4exp")
        self.assertEqual(sum(m["count"] for m in self.geom["modules"].values()), self.geom["n_tensors"])

    def test_every_mapped_target_exists_and_dequantizes(self):
        for peft_module, target in conv.MODULE_MAPS["qwen4exp"].items():
            name = f"blk.*.{target}.weight"
            self.assertIn(name, self.geom["modules"],
                          f"{peft_module} -> {target}: not in the pinned GGUF header")
            for dims, dtype in self.geom["modules"][name]["variants"]:
                self.assertIn(dtype, self.DEQUANT_TYPES,
                              f"{name}: ggml type {dtype} has no fold dequantizer")

    def test_gdn_fused_input_is_NOT_mapped(self):
        # the GDN layers fuse q/k/v into attn_qkv(_gate), which the fold whitelist refuses;
        # a PEFT module touching it must land in the unmapped list, never silently folded
        for forbidden in ("linear_attn.in_proj_qkvz", "linear_attn.in_proj_ba", "linear_attn.in_proj_qkv"):
            self.assertNotIn(forbidden, conv.MODULE_MAPS["qwen4exp"])

    def test_qwen4_peft_key_converts_to_fused_names(self):
        # the real Pi-LoRA shape: layer 39 (a full-attention layer of the interval-4 geometry)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "peft"
            a_q = np.ones((8, 2048), np.float32)
            b_q = np.full((8192, 8), 2.0, np.float32)
            a_v = np.ones((8, 2048), np.float32)
            b_v = np.full((512, 8), 3.0, np.float32)
            write_peft(src, {
                "base_model.model.model.layers.39.self_attn.q_proj.lora_A.weight": ([8, 2048], a_q),
                "base_model.model.model.layers.39.self_attn.q_proj.lora_B.weight": ([8192, 8], b_q),
                "base_model.model.model.layers.39.self_attn.v_proj.lora_A.weight": ([8, 2048], a_v),
                "base_model.model.model.layers.39.self_attn.v_proj.lora_B.weight": ([512, 8], b_v),
            }, alpha=16.0)
            out = Path(td) / "pi.gguf"
            report = conv.convert(src, out, "qwen4exp", None, None, False)
            self.assertEqual(report["pairs"], 2)
            kv, tensors, _ = read_gguf(out)
            self.assertEqual(kv["general.architecture"], "qwen4exp")
            names = {t[0]: t[1] for t in tensors}
            self.assertEqual(names["blk.39.attn_q.weight.lora_a"], [2048, 8])
            self.assertEqual(names["blk.39.attn_q.weight.lora_b"], [8, 8192])
            self.assertEqual(names["blk.39.attn_v.weight.lora_a"], [2048, 8])
            self.assertEqual(names["blk.39.attn_v.weight.lora_b"], [8, 512])


if __name__ == "__main__":
    unittest.main()
