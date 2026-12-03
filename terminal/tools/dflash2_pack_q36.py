# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Pack a llama.cpp-format DFlash2 drafter GGUF (Qwen3.6-35B-A3B, Q8_0) into the engine's DF2P v1 runtime file.

    uv run tools/dflash2_pack_q36.py Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf out.df2p
    uv run tools/dflash2_pack_q36.py --check Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf out.df2p   (read back and verify the pack against the GGUF)

The pack format is the one tools/dflash2_pack.py writes and engine/src/core/dflash2.cpp load() reads: "DF2P", u32 version (1), u32 index_len,
a text index ("cfg <key> <value>", "t <name> <dtype> <rows> <cols> <offset> <bytes>", "end") padded so the data starts on a 4096 multiple,
then the tensors, each 256-byte aligned at its offset (from the end of the index). Matrices are [out][in]: rows of the weight matrix one
after the other, which is exactly the byte order a GGUF already stores its (in, out)-dims in, so every Q8_0 matrix and every f32 vector is
carried over as-is; only the selector's two codebooks change dtype (Q8_0 -> bf16, see below).

Name mapping (llama.cpp dflash GGUF -> the names dflash2.cpp find()): blk.N.attn_q/k/v -> layers.N.self_attn.{q,k,v}_proj.weight,
blk.N.attn_output -> self_attn.o_proj.weight, blk.N.attn_q_norm/k_norm -> self_attn.{q,k}_norm.weight, blk.N.attn_norm ->
input_layernorm.weight, blk.N.ffn_norm -> post_attention_layernorm.weight, blk.N.attn_conv_base -> attention_conv.base_kernel,
blk.N.attn_conv_proj -> attention_conv.kernel_projection.weight, blk.N.ffn_conv_base/proj -> mlp_conv.base_kernel /
mlp_conv.kernel_projection.weight, blk.N.ffn_gate/up/down -> mlp.{gate,up,down}_proj.weight, selector_hidden.weight ->
candidate_selector.hidden_projection.weight, selector_predecessor/successor.weight -> candidate_selector.{predecessor,successor}_codebook.

The two norms: llama.cpp's own dflash.cpp names them "enc.output_norm = encoder hidden_norm (after fc)" and "output_norm = decoder final
norm"; the engine applies hidden_norm.weight right after the fc gemm and norm.weight as the last norm before the head. So
enc.output_norm.weight -> hidden_norm.weight and output_norm.weight -> norm.weight. (The project plan's line "output_norm->hidden_norm"
is the other way round; llama.cpp, rustingstrata and the DSpark pack in Niko1221/Strata all agree with the mapping used here.)

The conv base kernels: the GGUF stores them with ggml dims (n_embd, kernel, 2) - channel fastest, then tap, then the two sides (0 = the
conv before q/gate, 1 = the conv after o/down). That is byte-identical to what dflash2.cpp reads: base[o * N + c] for the two taps, the
finish side at base + 2 * N. The bytes are copied unchanged; the index line folds the two slow dims into rows (rows = kernel * 2 = 4,
cols = n_embd), like the reference pack does for the safetensors' [2, 2, n_embd] tensor.

The selector codebooks: the GGUF quantizes them Q8_0 (rows = full vocab, rank fastest); the engine's df2_select gathers bf16 rows by token
id, so each block is dequantized (d fp16 * q int8, exact in f32) and rounded to bf16 (round-to-nearest-even). The result is not bit-exact
to the original bf16 checkpoint - it carries the Q8_0 error of the GGUF - but it is the same path the engine's own Q8_0 weights take.

cfg: every value is read from the GGUF metadata (dflash.*, tokenizer.ggml.*), not hardcoded. Extra keys the engine's load() ignores today
(block, conv_kernel, top_k, source, rope_sections) are written anyway: their hardcoded engine constants match this drafter except
rope_sections [64, 0, 0, 0] (partial RoPE), which W2 of the port must read from here.
"""
import sys

if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import pathlib
import struct

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gguf_reader  # noqa: E402  (the repo's header-only GGUF v3 reader, same directory)

# the names engine/src/core/dflash2.cpp looks up (find()/f32()/gemm()), for the checker
ENGINE_CFG_KEYS = ("hidden", "layers", "heads", "kv_heads", "head_dim", "inter", "window", "rope_theta", "eps",
                   "conv_group", "rank", "mask_token", "vocab", "taps")


def expected_pack_names(L):
    names = ["fc.weight", "hidden_norm.weight", "norm.weight"]
    for l in range(L):
        p = "layers.%d." % l
        names += [p + n + ".weight" for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                              "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
                                              "attention_conv.kernel_projection", "mlp_conv.kernel_projection")]
        names += [p + n + ".weight" for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm")]
        names += [p + "attention_conv.base_kernel", p + "mlp_conv.base_kernel"]
    names += ["candidate_selector.hidden_projection.weight", "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"]
    return names


def f32_to_bf16_bits(w):
    """float32 ndarray -> uint16 bf16 bits, round-to-nearest-even (the engine reads bf16f(bits) = bits << 16)."""
    bits = np.ascontiguousarray(w, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def quant_q4_0(w):
    """w: float32 [rows, cols], cols % 32 == 0 -> ggml Q4_0 blocks (fp16 d, value i in the low nibble).
    ggml's quantize_row_q4_0_ref: d = amax_signed / -8, q = min(15, int(x / d + 8.5))."""
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32).astype(np.float32)
    idx = np.abs(b).argmax(axis=-1)
    mx = np.take_along_axis(b, idx[..., None], axis=-1)[..., 0]
    d = mx / np.float32(-8.0)
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0).astype(np.float32)
    q = np.minimum(15, (b * inv[..., None] + np.float32(8.5)).astype(np.int32)).astype(np.uint8)
    out = np.empty((rows, cols // 32, 18), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    return out.tobytes()


def dequant_q8_chunks(fh, gguf_base, tensor, rows_per_step=16384):
    """a GGUF Q8_0 tensor -> generator of float32 ndarrays [rows][cols] (ggml dims (dim0, dim1) -> rows = dim1)."""
    rows, cols = tensor.shape[1], tensor.shape[0]
    fh.seek(gguf_base + tensor.offset)
    for r0 in range(0, rows, rows_per_step):
        n = min(rows_per_step, rows - r0)
        raw = np.frombuffer(fh.read(n * (cols // 32) * 34), dtype=np.uint8)
        if raw.size != n * (cols // 32) * 34:
            raise ValueError("%s: the GGUF is shorter than its index" % tensor.name)
        blocks = raw.reshape(n, cols // 32, 34)
        d = blocks[..., :2].view(np.uint16).view(np.float16).astype(np.float32)
        q = blocks[..., 2:].view(np.int8).astype(np.float32)
        yield (d * q).reshape(n, cols)


def dequant_q8_to_bf16(fh, gguf_base, tensor, rows_per_step=16384):
    """a GGUF Q8_0 tensor (rows = ggml dim1, cols = ggml dim0) -> generator of bf16-bytes chunks, row order preserved."""
    rows, cols = tensor.shape[1], tensor.shape[0]
    fh.seek(gguf_base + tensor.offset)
    for r0 in range(0, rows, rows_per_step):
        n = min(rows_per_step, rows - r0)
        raw = np.frombuffer(fh.read(n * (cols // 32) * 34), dtype=np.uint8)
        if raw.size != n * (cols // 32) * 34:
            raise ValueError("%s: the GGUF is shorter than its index" % tensor.name)
        blocks = raw.reshape(n, cols // 32, 34)
        d = blocks[..., :2].view(np.uint16).view(np.float16).astype(np.float32)   # the ggml block scale is an IEEE half, not bf16 bits
        q = blocks[..., 2:].view(np.int8).astype(np.float32)
        yield f32_to_bf16_bits(d * q).tobytes()                            # d * q is exact in f32


class Builder:
    """reads the GGUF once, yields the cfg lines and the tensor index, then streams the tensor bytes in index order."""

    def __init__(self, gguf_path, q4=False):
        self.q4 = q4
        self.gguf_path = pathlib.Path(gguf_path)
        self.g = gguf_reader.GGUFFile(self.gguf_path)
        m = self.g.metadata
        if m.get("general.architecture") != "dflash":
            raise ValueError("%s: architecture %r, this tool packs llama.cpp 'dflash' drafters" % (self.gguf_path, m.get("general.architecture")))
        self.gguf = {t.name: t for t in self.g.tensors}
        self.N = int(m["dflash.embedding_length"])
        self.L = int(m["dflash.block_count"])
        self.rank = int(m["dflash.selector_rank"])
        self.vocab = len(m["tokenizer.ggml.tokens"])
        self.kv = int(m["dflash.attention.head_count_kv"])
        self.nh = int(m["dflash.attention.head_count"])
        self.hd = int(m["dflash.attention.key_length"])
        self.inter = int(m["dflash.feed_forward_length"])
        self.kernel = int(m["dflash.conv_kernel_size"])
        self.group = int(m["dflash.conv_group_size"])
        self.taps = [int(x) for x in m["dflash.target_layers"]]
        self.sections = [int(x) for x in m.get("dflash.rope.dimension_sections", [])]
        self._check_geometry()

    def _check_geometry(self):
        if self.kernel != 2 or self.N % self.group or (self.N * 2 * self.kernel) % 32:
            raise ValueError("this tool writes the 2-tap conv layout dflash2.cpp reads; conv_kernel=%d" % self.kernel)
        if self.N % 32 or self.inter % 32 or self.rank % 32 or self.vocab * self.rank % 32:
            raise ValueError("every q8_0 row must be a whole number of 32-value blocks")
        if self.N * self.kv * self.hd != 0 and self.nh * self.hd % 8 or self.N % 8:
            raise ValueError("the engine tiles q8_0 in groups of 8 rows")

    def _want(self, name, dtype, dims):
        t = self.gguf.get(name)
        if t is None:
            raise ValueError("%s: the GGUF does not have the tensor this drafter needs" % name)
        if t.type_name != dtype or (dims is not None and t.shape != dims):
            raise ValueError("%s: GGUF has %s %s, expected %s %s" % (name, t.type_name, t.shape, dtype, dims))
        return t

    def plan(self):
        """-> (cfg_lines, [ {name, dtype, rows, cols, bytes, gguf} ], gguf tensor for each pack tensor)"""
        m = self.g.metadata
        projected = 2 * self.kernel * (self.N // self.group)
        items = []  # (pack_name, dtype, rows, cols, gguf_name, gguf_dtype, gguf_dims, action)

        def mat(name, gguf_name):
            items.append((name, "q4_0" if self.q4 else "q8_0", None, None, gguf_name, "Q8_0", None,
                          "requant_q4_0" if self.q4 else "copy"))

        def vec(name, gguf_name, n):
            items.append((name, "f32", n, 1, gguf_name, "F32", [n], "copy"))

        mat("fc.weight", "fc.weight")                                            # rows/cols from the GGUF dims
        vec("hidden_norm.weight", "enc.output_norm.weight", self.N)              # llama.cpp: "encoder hidden_norm (after fc)"
        vec("norm.weight", "output_norm.weight", self.N)                         # llama.cpp: "decoder final norm"
        for l in range(self.L):
            g, p = "blk.%d." % l, "layers.%d." % l
            mat(p + "self_attn.q_proj.weight", g + "attn_q.weight")
            mat(p + "self_attn.k_proj.weight", g + "attn_k.weight")
            mat(p + "self_attn.v_proj.weight", g + "attn_v.weight")
            mat(p + "self_attn.o_proj.weight", g + "attn_output.weight")
            mat(p + "mlp.gate_proj.weight", g + "ffn_gate.weight")
            mat(p + "mlp.up_proj.weight", g + "ffn_up.weight")
            mat(p + "mlp.down_proj.weight", g + "ffn_down.weight")
            mat(p + "attention_conv.kernel_projection.weight", g + "attn_conv_proj.weight")
            mat(p + "mlp_conv.kernel_projection.weight", g + "ffn_conv_proj.weight")
            vec(p + "input_layernorm.weight", g + "attn_norm.weight", self.N)
            vec(p + "post_attention_layernorm.weight", g + "ffn_norm.weight", self.N)
            vec(p + "self_attn.q_norm.weight", g + "attn_q_norm.weight", self.hd)
            vec(p + "self_attn.k_norm.weight", g + "attn_k_norm.weight", self.hd)
            items.append((p + "attention_conv.base_kernel", "f32", 2 * self.kernel, self.N,
                          g + "attn_conv_base", "F32", [self.N, self.kernel, 2], "copy"))
            items.append((p + "mlp_conv.base_kernel", "f32", 2 * self.kernel, self.N,
                          g + "ffn_conv_base", "F32", [self.N, self.kernel, 2], "copy"))
        mat("candidate_selector.hidden_projection.weight", "selector_hidden.weight")
        cb_dtype = "q4_0" if self.q4 else "bf16"
        cb_action = "requant_q4_0" if self.q4 else "dequant_bf16"
        items.append(("candidate_selector.predecessor_codebook", cb_dtype, self.vocab, self.rank,
                      "selector_predecessor.weight", "Q8_0", [self.rank, self.vocab], cb_action))
        items.append(("candidate_selector.successor_codebook", cb_dtype, self.vocab, self.rank,
                      "selector_successor.weight", "Q8_0", [self.rank, self.vocab], cb_action))

        tensors = []
        for name, dtype, rows, cols, gname, gdtype, gdims, action in items:
            t = self._want(gname, gdtype, gdims) if gdims else self._want(gname, gdtype, None)
            if gdims is None:  # matrix: GGUF dims (in, out) -> pack rows = out, cols = in
                if len(t.shape) != 2:
                    raise ValueError("%s: GGUF dims %s, expected a 2-D matrix" % (gname, t.shape))
                rows, cols = t.shape[1], t.shape[0]
            if action == "copy":
                nbytes = t.expected_bytes()
                if dtype == "q8_0" and (cols % 32 or rows * cols // 32 * 34 != nbytes):
                    raise ValueError("%s: %d q8_0 bytes for %dx%d" % (name, nbytes, rows, cols))
            elif action == "requant_q4_0":
                if cols % 32:
                    raise ValueError("%s: q4_0 needs cols %% 32, got %d" % (name, cols))
                nbytes = rows * cols // 32 * 18
            else:
                nbytes = rows * cols * 2  # bf16
            tensors.append({"name": name, "dtype": dtype, "rows": rows, "cols": cols, "bytes": nbytes,
                            "gguf": t, "action": action})
        used = {e["gguf"].name for e in tensors}
        extra = [t.name for t in self.g.tensors if t.name not in used]
        if extra:
            raise ValueError("the GGUF has %d tensor(s) this tool does not map: %s" % (len(extra), ", ".join(sorted(extra)[:8])))

        def fmt(x):
            return ("%.6g" % x) if isinstance(x, float) else str(x)

        meta = {
            "hidden": self.N, "layers": self.L, "heads": self.nh, "kv_heads": self.kv, "head_dim": self.hd,
            "inter": self.inter, "window": int(m["dflash.attention.sliding_window"]),
            "rope_theta": float(m["dflash.rope.freq_base"]),
            "eps": float(m["dflash.attention.layer_norm_rms_epsilon"]), "block": int(m["dflash.block_size"]),
            "conv_group": self.group, "conv_kernel": self.kernel, "mask_token": int(m["tokenizer.ggml.mask_token_id"]),
            "rank": self.rank, "top_k": int(m["dflash.selector_top_k"]), "taps": ",".join(str(x) for x in self.taps),
            "vocab": self.vocab, "source": "llama.cpp_dflash_GGUF_Q8_0_to_%s_" % ("Q4_0" if self.q4 else "Q8_0")
                         + str(m.get("general.name", "unknown")).replace(" ", "_"),
            "rope_sections": ",".join(str(x) for x in self.sections) if self.sections else "0",
        }
        cfg_lines = ["cfg %s %s" % (k, fmt(v).replace(" ", "_")) for k, v in meta.items()]
        return cfg_lines, tensors

    def index_lines(self, cfg_lines, tensors):
        off = 0
        for t in tensors:
            off = (off + 255) & ~255
            t["offset"] = off
            off += t["bytes"]
        lines = list(cfg_lines)
        for t in tensors:
            lines.append("t %s %s %d %d %d %d" % (t["name"], t["dtype"], t["rows"], t["cols"], t["offset"], t["bytes"]))
        lines.append("end")
        return lines, off

    def pack(self, out_path, say=print):
        cfg_lines, tensors = self.plan()
        lines, total = self.index_lines(cfg_lines, tensors)
        js = ("\n".join(lines) + "\n").encode()
        js += b" " * ((-(len(js) + 12)) % 4096)
        with open(out_path, "wb") as o:
            o.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
            base = o.tell()
            with open(self.gguf_path, "rb") as fh:
                for t in tensors:
                    o.seek(base + t["offset"])
                    if t["action"] == "copy":
                        left = t["gguf"].expected_bytes()
                        fh.seek(self.g.data_start + t["gguf"].offset)
                        while left:
                            block = fh.read(min(left, 1 << 24))
                            if not block:
                                raise ValueError("%s: the GGUF is shorter than its index" % t["name"])
                            o.write(block)
                            left -= len(block)
                    elif t["action"] == "requant_q4_0":
                        for w in dequant_q8_chunks(fh, self.g.data_start, t["gguf"]):
                            o.write(quant_q4_0(w))
                    else:
                        for chunk in dequant_q8_to_bf16(fh, self.g.data_start, t["gguf"]):
                            o.write(chunk)
            o.seek(base + total)
            o.truncate(base + total)
        say("wrote %s: %d tensors, %.1f MB" % (out_path, len(tensors), (base + total) / 1e6))
        return base + total


def check(gguf_path, pack_path, say=print, q4=False):
    """read the pack back: parse the index, list every tensor line against the GGUF form, verify cfg completeness. -> (ok, problems)"""
    b = Builder(gguf_path, q4=q4)
    want_cfg, want_tensors = b.plan()
    _, want_total = b.index_lines(want_cfg, [dict(t) for t in want_tensors])
    problems = []

    def bad(msg):
        problems.append(msg)
        say("FAIL " + msg)

    with open(pack_path, "rb") as fh, open(gguf_path, "rb") as gh:
        if fh.read(4) != b"DF2P":
            bad("not a DF2P pack")
            return False, problems
        version, index_len = struct.unpack("<II", fh.read(8))
        if version != 1:
            bad("version %d" % version)
        index = fh.read(index_len).decode()
        base = 12 + index_len
        if base % 4096:
            bad("the data starts at %d, not on a 4096 multiple" % base)
        cfg_lines, tensors = [], []
        for line in index.split("\n"):
            w = line.split()
            if not w or w[0] == "end":
                continue
            if w[0] == "cfg":
                cfg_lines.append(line)
            elif w[0] == "t":
                tensors.append({"name": w[1], "dtype": w[2], "rows": int(w[3]), "cols": int(w[4]), "offset": int(w[5]), "bytes": int(w[6])})
            else:
                bad("index line %r" % line)
        fh.seek(0, 2)
        size = fh.tell()

        # cfg: every key the engine's load() reads must be there; the rest must match what the GGUF says
        keys = [l.split()[1] for l in cfg_lines]
        for k in ENGINE_CFG_KEYS:
            if k not in keys:
                bad("cfg %s is missing (engine/src/core/dflash2.cpp load reads it)" % k)
        if cfg_lines != want_cfg:
            for got, want in zip(cfg_lines, want_cfg):
                if got != want:
                    bad("cfg line %r, expected %r" % (got, want))
        if len(cfg_lines) != len(want_cfg):
            bad("%d cfg lines, expected %d" % (len(cfg_lines), len(want_cfg)))

        # tensors: names, dtypes, geometry, alignment and byte counts against the GGUF forms
        if [t["name"] for t in tensors] != [t["name"] for t in want_tensors]:
            bad("the tensor set/order differs from the engine's name list")
        off = 0
        for t, want in zip(tensors, want_tensors):
            off = (off + 255) & ~255
            if t["offset"] != off:
                bad("%s: offset %d, expected %d (256-aligned from the index end)" % (t["name"], t["offset"], off))
            off = t["offset"] + t["bytes"]
            g = want["gguf"]
            if (t["dtype"], t["rows"], t["cols"]) != (want["dtype"], want["rows"], want["cols"]):
                bad("%s: %s %dx%d, expected %s %dx%d (GGUF %s %s)" % (t["name"], t["dtype"], t["rows"], t["cols"],
                                                                      want["dtype"], want["rows"], want["cols"], g.type_name, g.shape))
                continue
            per = {"q8_0": lambda r, c: r * c // 32 * 34, "q4_0": lambda r, c: r * c // 32 * 18,
                   "f32": lambda r, c: r * c * 4, "bf16": lambda r, c: r * c * 2}[t["dtype"]]
            if t["bytes"] != per(t["rows"], t["cols"]):
                bad("%s: %d bytes for %s %dx%d" % (t["name"], t["bytes"], t["dtype"], t["rows"], t["cols"]))
            if t["dtype"] not in ("bf16", "q4_0") and t["bytes"] != g.expected_bytes():
                bad("%s: %d bytes, the GGUF tensor has %d" % (t["name"], t["bytes"], g.expected_bytes()))
            if t["dtype"] == "bf16" and t["rows"] != int(len(b.g.metadata["tokenizer.ggml.tokens"])):
                bad("%s: %d rows, the vocab is %d" % (t["name"], t["rows"], b.vocab))
        if off != want_total:
            bad("the index ends at %d, the plan says %d" % (off, want_total))
        if size != base + off:
            bad("the file is %d bytes, the index says %d" % (size, base + off))

        # spot-check the codebook dequant: first and last row of each book against a fresh dequant of the GGUF blocks
        # (bf16 rows must match exactly; q4_0 rows are a requantisation, so they must stay inside the q4 step)
        for name in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
            t = next(x for x in tensors if x["name"] == name)
            g = b.gguf["selector_predecessor.weight" if "predecessor" in name else "selector_successor.weight"]
            for row in (0, t["rows"] - 1):
                gh.seek(b.g.data_start + g.offset + row * (t["cols"] // 32) * 34)
                blocks = np.frombuffer(gh.read((t["cols"] // 32) * 34), np.uint8).reshape(t["cols"] // 32, 34)
                d = blocks[:, :2].view(np.uint16).view(np.float16).astype(np.float32).reshape(-1, 1)
                q = blocks[:, 2:].view(np.int8).astype(np.float32)
                want_row = (d * q).reshape(-1)
                if t["dtype"] == "bf16":
                    fh.seek(base + t["offset"] + row * t["cols"] * 2)
                    got16 = np.frombuffer(fh.read(t["cols"] * 2), dtype=np.uint16)
                    if not np.array_equal(got16, f32_to_bf16_bits(want_row.reshape(1, -1)).reshape(-1)):
                        bad("%s row %d: the bf16 bytes are not the Q8_0 dequant of the GGUF" % (name, row))
                else:  # q4_0: decode the pack row and stay within the block's quantisation step
                    fh.seek(base + t["offset"] + row * (t["cols"] // 32) * 18)
                    qb = np.frombuffer(fh.read((t["cols"] // 32) * 18), np.uint8).reshape(t["cols"] // 32, 18)
                    qd = qb[:, :2].view(np.uint16).view(np.float16).astype(np.float32).reshape(-1, 1)
                    lo = (qb[:, 2:] & 0x0F).astype(np.float32) - 8.0
                    hi = (qb[:, 2:] >> 4).astype(np.float32) - 8.0
                    got_row = (np.concatenate((lo, hi), axis=1) * qd).reshape(-1)[:t["cols"]]
                    step = np.abs(want_row).max()
                    if not np.all(np.abs(got_row - want_row) <= 0.12 * step + 1e-6):
                        bad("%s row %d: the q4_0 row deviates from the Q8_0 dequant beyond its step" % (name, row))
    say("checked %s: %d cfg lines, %d tensors, %d bytes, %d problems" % (pack_path, len(cfg_lines), len(tensors), size, len(problems)))
    return not problems, problems


def main():
    args = sys.argv[1:]
    q4 = False
    if "--q4_0" in args:
        q4 = True
        args = [a for a in args if a != "--q4_0"]
    if len(args) == 3 and args[0] == "--check":
        ok, problems = check(args[1], args[2], q4=q4)
        sys.exit(0 if ok else 1)
    if len(args) != 2:
        sys.exit(__doc__)
    Builder(args[0], q4=q4).pack(args[1])


if __name__ == "__main__":
    main()
