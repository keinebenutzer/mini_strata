# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Welle 4b: GGUF-Manifest fuer den GPU-Paritaets-Harness.

Liest den GGUF-Header (Magic, Metadaten, Tensor-Verzeichnis) selbst - ohne Paket,
ohne den Baum anzufassen.  Schreibt:
  scratch/gemma4k/manifest.tsv   name <TAB> type <TAB> ne0 <TAB> ne1 <TAB> ne2 <TAB> abs_offset <TAB> n_bytes
  scratch/gemma4k/geometry.json  die Gemma4Geometry-Werte aus den Metadaten
Typ-Nummern sind die im Datei-Tensorfeld stehenden (strata types.hpp: Q2_K=10, Q4_K=12, Q6_K=14, Q8_0=8, Q4_0=2).
"""
import collections
import json
import struct

GGUF = "/workspace/hermes/gemma-4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf"
OUT = "/work/hermes/home/.hermes/cache/scratch/gemma4k"

T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32, T_BOOL, T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = range(13)
# (struct-Format, elementgroesse) je Elementtyp
FMT = {T_UINT8: ("B", 1), T_INT8: ("b", 1), T_UINT16: ("H", 2), T_INT16: ("h", 2),
       T_UINT32: ("I", 4), T_INT32: ("i", 4), T_FLOAT32: ("f", 4), T_INT64: ("q", 8),
       T_UINT64: ("Q", 8), T_FLOAT64: ("d", 8), T_BOOL: ("B", 1)}


def rd_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def rd_val(f, vt):
    if vt == T_STRING:
        return rd_str(f)
    fmt, sz = FMT[vt]
    return struct.unpack("<" + fmt, f.read(sz))[0]


def main():
    f = open(GGUF, "rb")
    magic = f.read(4)
    assert magic == b"GGUF", magic
    version = struct.unpack("<I", f.read(4))[0]
    n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
    print(f"GGUF v{version}: {n_tensors} Tensoren, {n_kv} Metadaten")

    meta = {}
    for _ in range(n_kv):
        key = rd_str(f)
        vt = struct.unpack("<I", f.read(4))[0]
        if vt == T_ARRAY:
            et = struct.unpack("<I", f.read(4))[0]
            cnt = struct.unpack("<Q", f.read(8))[0]
            if et == T_STRING:
                meta[key] = [rd_str(f) for _ in range(cnt)]
            else:
                fmt, sz = FMT[et]
                meta[key] = list(struct.unpack(f"<{cnt}{fmt}", f.read(cnt * sz)))
        else:
            meta[key] = rd_val(f, vt)

    # Tensor-Verzeichnis erst komplett lesen, erst DANACH beginnt der Datenblock
    infos = []
    for _ in range(n_tensors):
        name = rd_str(f)
        nd = struct.unpack("<I", f.read(4))[0]
        dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
        while len(dims) < 3:
            dims.append(1)
        dtype = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        infos.append((name, dtype, dims, off))
    header_end = f.tell()
    align = int(meta.get("general.alignment", 32))
    data_start = header_end + ((-header_end) % align)
    print(f"Datenabschnitt ab Byte {data_start} (Alignment {align}, Header-Ende {header_end})")

    rows = []
    for name, dtype, dims, off in infos:
        d = list(dims) + [1, 1, 1]
        rows.append((name, dtype, d[0], d[1], d[2], data_start + off, d[0] * d[1] * d[2]))

    def g(key, default=None):
        return meta.get("gemma4." + key, default)
    geo = {
        "n_embd": g("embedding_length"), "n_layers": g("block_count"),
        "n_head": g("attention.head_count"),
        "head_dim_full": g("attention.key_length"), "head_dim_swa": g("attention.key_length_swa"),
        "n_rot_full": g("rope.dimension_count"), "n_rot_swa": g("rope.dimension_count_swa"),
        "rope_base_full": g("rope.freq_base"), "rope_base_swa": g("rope.freq_base_swa"),
        "n_expert": g("expert_count"), "n_expert_used": g("expert_used_used", g("expert_used_count")),
        "n_ff_expert": g("expert_feed_forward_length"), "n_ff_shared": g("feed_forward_length"),
        "sliding_window": g("attention.sliding_window"),
        "rms_eps": g("attention.layer_norm_rms_epsilon"), "softcap": g("final_logit_softcapping"),
        "n_vocab": len(meta.get("tokenizer.ggml.tokens", [])),
        "head_kv": meta.get("gemma4.attention.head_count_kv"),
        "swa_pattern": meta.get("gemma4.attention.sliding_window_pattern"),
    }
    geo["n_expert_used"] = g("expert_used_count")
    print(json.dumps({k: v for k, v in geo.items() if k not in ("head_kv", "swa_pattern")}, indent=1))
    print("head_kv:", geo["head_kv"])
    print("swa_pattern:", geo["swa_pattern"])

    with open(OUT + "/manifest.tsv", "w") as mf:
        for name, dtype, ne0, ne1, ne2, off, nv in rows:
            mf.write(f"{name}\t{dtype}\t{ne0}\t{ne1}\t{ne2}\t{off}\t{nv}\n")
    with open(OUT + "/geometry.json", "w") as gf:
        json.dump(geo, gf)

    roles = collections.defaultdict(collections.Counter)
    for name, dtype, ne0, ne1, ne2, off, nv in rows:
        base = name.split(".")[-2] if name.endswith(".weight") or name.endswith(".scale") else name.split(".")[-1]
        roles[base][dtype] += 1
    for r, c in sorted(roles.items()):
        print(f"{r:24s} {dict(c)}")
    for name in ("blk.0.ffn_down.weight", "blk.5.ffn_down.weight", "blk.0.ffn_gate.weight",
                 "blk.5.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.5.ffn_up.weight",
                 "blk.0.attn_q.weight", "blk.5.attn_q.weight", "token_embd.weight",
                 "blk.0.attn_output.weight", "blk.5.attn_output.weight", "blk.0.attn_k.weight",
                 "blk.5.attn_k.weight", "blk.0.attn_v.weight"):
        for r in rows:
            if r[0] == name:
                print(name, "type", r[1], "ne", (r[2], r[3], r[4]), "n_vals", r[6], "off", r[5])
    f.close()


main()
