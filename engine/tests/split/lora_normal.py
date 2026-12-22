"""CPU regression for normal-engine folding; synthetic files, not complete models.

Both doors are compared on the same base + adapter: the offline fold (lora_gguf_patch --normal,
written to out.gguf and read back by the native reader) and the runtime fold (the artifact reader's
GgufFile::apply_lora, dumped by lora_reader_test).  Tolerance contract: exact for F32 targets,
Q8_0 rounding tolerance otherwise (the largest |f16 scale| over the reference blocks, times 0.6 -
the same yardstick lora_roundtrip.py uses).

Source-type pins: the reader's dequantizer mirror (lora_dequantize_source in gguf_reader.hpp) is a
line-for-line copy of conv::dequantize, and every source type it covers is pinned here against the
offline fold - Q4_K, F16, Q8_0 (the original three) plus Q5_K, Q6_K, BF16, Q2_0, IQ4_NL and IQ4_XS.
The block types are generated as random bytes with plausible f16 scales (every value stays finite
and well inside the Q8_0 range), and `original` - the floats the fold starts from - comes from a
Python transcription of conv::dequantize's case for the same bytes, so a drift between the C++
mirror and conv shows up as a fold mismatch here.  All six types are generatable this way; none
needs a real quantizer.

Q2_0 needs one extra ingredient on the offline side: the tool's load repacks it to Q4_0 (the
values are the same, so the Python reference still holds), and write_gguf's guard throws when a
mixed-quantization file folds away its last mixed tensor - so the Q2_0 case carries a second,
untargeted IQ3_S tensor as the marker that keeps one mixed tensor alive.  The untouched sibling is
named outside conv::wanted_type's tables so convert_small_tensors leaves its Q4_K bytes alone too.
"""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from lora_synth import gguf_bytes, fold, q8_blocks, dequant_q8, GG_STRING, GG_F32
from lora_roundtrip import parse_gguf

tool, reader, harness = map(lambda p: str(Path(p).resolve()), sys.argv[1:4])


def parse_dump(raw):
    """The harness dump: manifest lines ("name type ne0..ne3 nbytes"), a "--" line, then the payload
    bytes in manifest order.  Returns name -> ([ne0..ne3], type, nbytes, offset in blob)."""
    head, blob = raw.split(b'--\n', 1)
    man, off = {}, 0
    for line in head.decode().splitlines():
        f = line.split()
        man[f[0]] = ([int(x) for x in f[2:6]], int(f[1]), int(f[6]), off)
        off += int(f[6])
    return man, blob


def q8_dmax(raw):
    """The largest |f16 scale| over a Q8_0 payload - the rounding tolerance's yardstick."""
    return max(abs(struct.unpack('<e', raw[b * 34:b * 34 + 2])[0]) for b in range(len(raw) // 34))


# ---- source-type generators and conv::dequantize transcriptions (the pins' reference side) ------

KVALS = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def f16(b):
    """conv's h2f: f16 -> f32 is exact for every finite/subnormal value, numpy agrees bit for bit."""
    return np.float32(np.frombuffer(b, dtype='<f2')[0])


def f16b(x):
    return struct.pack('<e', x)


def rb(n):
    return bytes(rng.integers(0, 256, n, dtype=np.uint8))


def smk4(j, q):
    """conv's scale_min_k4."""
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def deq_q5k(raw):  # 176-byte block: d, mn, scales (12 bytes - the sub-block scales pack their high
                   # bits into the following bytes, so smk4 reads up to sc[11]), qh[32], ql[128]
    d, mn = f16(raw[0:2]), f16(raw[2:4])
    sc, qh, ql = raw[4:16], raw[16:48], raw[48:176]
    out = np.empty(256, dtype='<f4')
    o, is_, u1, u2 = 0, 0, 1, 2
    for j in range(0, 256, 64):
        s1, m1 = smk4(is_, sc)
        s2, m2 = smk4(is_ + 1, sc)
        d1, mm1 = np.float32(d) * np.float32(s1), np.float32(mn) * np.float32(m1)
        d2, mm2 = np.float32(d) * np.float32(s2), np.float32(mn) * np.float32(m2)
        for l in range(32):
            out[o] = d1 * np.float32((ql[l] & 0xF) + (16 if qh[l] & u1 else 0)) - mm1
            o += 1
        for l in range(32):
            out[o] = d2 * np.float32((ql[l] >> 4) + (16 if qh[l] & u2 else 0)) - mm2
            o += 1
        ql = ql[32:]
        is_ += 2
        u1 <<= 2
        u2 <<= 2
    return out


def q5k_block():
    return f16b(0.01) + f16b(0.02) + rb(8) + rb(4) + rb(32) + rb(128)


def deq_q6k(raw):  # 210-byte block: ql[128], qh[64] at +128, scales[16] (int8) at +192, d at +208
    d = f16(raw[208:210])
    sc = np.frombuffer(raw[192:208], dtype=np.int8)
    out = np.empty(256, dtype='<f4')
    qlp, qhp, scp, o = 0, 128, 0, 0
    for h in (0, 128):
        for l in range(32):
            is_ = l // 16
            q1 = ((raw[qlp + l] & 0xF) | (((raw[qhp + l] >> 0) & 3) << 4)) - 32
            q2 = ((raw[qlp + l + 32] & 0xF) | (((raw[qhp + l] >> 2) & 3) << 4)) - 32
            q3 = ((raw[qlp + l] >> 4) | (((raw[qhp + l] >> 4) & 3) << 4)) - 32
            q4 = ((raw[qlp + l + 32] >> 4) | (((raw[qhp + l] >> 6) & 3) << 4)) - 32
            # conv writes stride-32 interleaved: o[l], o[l+32], o[l+64], o[l+96]
            out[o + l] = np.float32(d) * np.float32(sc[scp + is_]) * np.float32(q1)
            out[o + l + 32] = np.float32(d) * np.float32(sc[scp + is_ + 2]) * np.float32(q2)
            out[o + l + 64] = np.float32(d) * np.float32(sc[scp + is_ + 4]) * np.float32(q3)
            out[o + l + 96] = np.float32(d) * np.float32(sc[scp + is_ + 6]) * np.float32(q4)
        o += 128
        qlp += 64
        qhp += 32
        scp += 8
    return out


def q6k_block():
    return rb(128) + rb(64) + rb(16) + f16b(0.01)


def deq_q20(raw):  # 18-byte block: d + 64 two-bit codes
    d = f16(raw[0:2])
    return np.array([np.float32(d) * np.float32(((raw[2 + j // 4] >> (2 * (j % 4))) & 3) - 1)
                     for j in range(64)], dtype='<f4')


def q20_block():
    return f16b(0.01) + rb(16)


def deq_iq4nl(raw):  # 18-byte block: d + 32 four-bit codes into KVALS
    d = f16(raw[0:2])
    out = np.empty(32, dtype='<f4')
    for j in range(16):
        out[j] = np.float32(d) * np.float32(KVALS[raw[2 + j] & 0xF])
        out[j + 16] = np.float32(d) * np.float32(KVALS[raw[2 + j] >> 4])
    return out


def iq4nl_block():
    return f16b(0.01) + rb(16)


def deq_iq4xs(raw):  # 136-byte block: d, sh, sl[4], qs[128]
    d = f16(raw[0:2])
    sh = struct.unpack('<H', raw[2:4])[0]
    sl, qs = raw[4:8], raw[8:136]
    out = np.empty(256, dtype='<f4')
    o = 0
    for ib in range(8):
        ls = ((sl[ib // 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)
        dl = np.float32(d) * np.float32(ls - 32)
        for j in range(16):
            out[o + j] = dl * np.float32(KVALS[qs[ib * 16 + j] & 0xF])
            out[o + j + 16] = dl * np.float32(KVALS[qs[ib * 16 + j] >> 4])
        o += 32
    return out


def iq4xs_block():
    return f16b(0.001) + rb(2) + rb(4) + rb(128)


def deq_cat(raw, bsize, deq):
    """The source floats of a payload of whole blocks."""
    return np.concatenate([deq(raw[i:i + bsize]) for i in range(0, len(raw), bsize)])


rng = np.random.default_rng(42)
n_checks = 0   # every PASS line below counts as one check; the final line reports the total
with tempfile.TemporaryDirectory() as d:
    p = Path(d)
    for arch in ('qwen35moe', 'qwen4exp'):
        meta = [('general.architecture', GG_STRING, arch)]
        target = 'blk.0.attn_q.weight'
        expert = 'blk.0.ffn_up_exps.weight'
        other = 'blk.0.smooth_other.weight'   # outside conv::wanted_type's tables: convert_small_tensors
                                              # never touches it, so every case keeps its Q4_K bytes
        marker = 'blk.0.smooth_marker.weight'  # IQ3_S (21), 2 blocks of 110 bytes: the mixed-
                                              # quantization marker write_gguf's guard wants when the
                                              # Q2_0 target is repacked away at load; its name is
                                              # outside wanted_type's tables, so nothing converts it
        marker_raw = rb(220)
        a = rng.normal(0, .1, 512).astype('<f4')
        b = rng.normal(0, .1, 4).astype('<f4')
        frozen = bytes(288)
        dmp = p / 'reader.dump'
        for ty, raw, original in [(12, bytes(288), np.zeros(512, dtype='<f4')),
                                  (1, (w := rng.normal(0,.3,512).astype('<f2')).tobytes(), w.astype('<f4')),
                                  (8, (q := q8_blocks(rng.normal(0,.3,512).astype('<f4'))), dequant_q8(q)),
                                  # The mirror's remaining source types, pinned against the offline fold.
                                  (13, (r5 := q5k_block() + q5k_block()), deq_cat(r5, 176, deq_q5k)),
                                  (14, (r6 := q6k_block() + q6k_block()), deq_cat(r6, 210, deq_q6k)),
                                  (30, (bf := (rng.normal(0, .3, 512).astype('<f4').view(np.uint32) >> 16).astype('<u2')).tobytes(),
                                       (bf.astype(np.uint32) << 16).view('<f4')),
                                  (42, (r2 := q20_block() * 8), deq_cat(r2, 18, deq_q20)),
                                  (20, (rn := iq4nl_block() * 16), deq_cat(rn, 18, deq_iq4nl)),
                                  (23, (rx := iq4xs_block() + iq4xs_block()), deq_cat(rx, 136, deq_iq4xs))]:
            base, ad, out = [p / (x + '.gguf') for x in ('base','ad','out')]
            out.unlink(missing_ok=True)
            tensors = [(target,[256,2],ty,raw),(expert,[256,2,1],12,frozen),(other,[256,2],12,frozen)]
            if ty == 42:   # Q2_0: the offline tool repacks it to Q4_0 at load and write_gguf's guard
                           # throws when no mixed tensor survives - the marker keeps one alive
                tensors.append((marker,[256,2],21,marker_raw))
            base.write_bytes(gguf_bytes(meta, tensors))
            am = meta + [('general.type',GG_STRING,'adapter'),('adapter.type',GG_STRING,'lora'),('adapter.lora.alpha',GG_F32,4.)]
            ad.write_bytes(gguf_bytes(am, [(target+'.lora_a',[256,2],0,a.tobytes()),(target+'.lora_b',[2,2],0,b.tobytes())]))
            subprocess.run([tool,'--normal',str(base),str(ad),str(out)],check=True)
            subprocess.run([reader,str(out)],check=True)
            data = out.read_bytes(); _, ts, start = parse_gguf(data)
            dims, fmt, off = ts[target]; assert dims == [256,2] and fmt == 8
            actual = data[start+off:start+off+544]
            expected = q8_blocks(fold(original,2,256,a,b,2,4.))
            assert actual == expected, (arch,ty,'fold mismatch')
            for name in (expert,other):
                _, fmt, off = ts[name]; assert fmt == 12 and data[start+off:start+off+288] == frozen
            # The runtime path: the artifact reader folds the same base + adapter at load.
            subprocess.run([harness,str(base),str(ad),str(dmp)],check=True)
            man, blob = parse_dump(dmp.read_bytes())
            ne, rty, rnb, roff = man[target]
            assert ne == [256,2,1,1] and rty == 8 and rnb == 544, (arch,ty,'reader geometry')
            got = blob[roff:roff+rnb]
            tol = q8_dmax(expected) * 0.6
            diff = float(np.max(np.abs(dequant_q8(got) - dequant_q8(expected))))
            assert diff <= tol, (arch,ty,'reader fold vs offline fold',diff,tol)
            for name in (expert,other):
                ne, rty, rnb, roff = man[name]
                assert rty == 12 and rnb == 288 and blob[roff:roff+rnb] == frozen, (arch,ty,name,'frozen in reader dump')
            if ty == 42:
                ne, rty, rnb, roff = man[marker]
                assert rty == 21, (arch,'marker survived into the reader dump')
            n_checks += 1
            print(f'PASS {arch}: type {ty} -> Q8_0, offline fold, runtime fold, untouched bytes')
        out.unlink()
        # The float-side door: qwen35moe ssm_alpha folds to F32, exact bytes on both doors.
        if arch == 'qwen35moe':
            fs = 'blk.0.ssm_alpha.weight'
            w32 = rng.normal(0, .3, 512).astype('<f4')
            base.write_bytes(gguf_bytes(meta, [(fs,[256,2],0,w32.tobytes()),(expert,[256,2,1],12,frozen)]))
            ad.write_bytes(gguf_bytes(am, [(fs+'.lora_a',[256,2],0,a.tobytes()),(fs+'.lora_b',[2,2],0,b.tobytes())]))
            subprocess.run([tool,'--normal',str(base),str(ad),str(out)],check=True)
            data = out.read_bytes(); _, ts, start = parse_gguf(data)
            dims, fmt, off = ts[fs]; assert dims == [256,2] and fmt == 0, (arch,'float-side offline type')
            exp = data[start+off:start+off+2048]
            assert exp == fold(w32,2,256,a,b,2,4.).tobytes(), (arch,'float-side offline fold')
            subprocess.run([harness,str(base),str(ad),str(dmp)],check=True)
            man, blob = parse_dump(dmp.read_bytes())
            ne, rty, rnb, roff = man[fs]
            assert ne == [256,2,1,1] and rty == 0 and rnb == 2048, (arch,'float-side reader geometry')
            assert blob[roff:roff+rnb] == exp, (arch,'float-side reader vs offline, byte-identical F32')
            n_checks += 1
            print(f'PASS {arch}: float-side ssm_alpha -> F32, reader byte-identical to offline')
            out.unlink()
        bad = 'blk.0.hc_attn_down.weight'
        base.write_bytes(gguf_bytes(meta, [(bad,[256,2],12,frozen)]))
        ad.write_bytes(gguf_bytes(am, [(bad+'.lora_a',[256,2],0,a.tobytes()),(bad+'.lora_b',[2,2],0,b.tobytes())]))
        r = subprocess.run([tool,'--normal',str(base),str(ad),str(out)],capture_output=True)
        assert r.returncode != 0 and not out.exists() and b'unsupported native projection' in r.stderr
        r2 = subprocess.run([harness,str(base),str(ad),str(dmp)],capture_output=True)
        assert r2.returncode != 0 and b'unsupported native projection' in r2.stderr, (arch,'reader refusal')
        # A frozen target through the runtime path: experts stay as they are.
        base.write_bytes(gguf_bytes(meta, [(expert,[256,2,1],12,frozen)]))
        ad.write_bytes(gguf_bytes(am, [(expert+'.lora_a',[256,2],0,a.tobytes()),(expert+'.lora_b',[2,2],0,b.tobytes())]))
        r3 = subprocess.run([harness,str(base),str(ad),str(dmp)],capture_output=True)
        assert r3.returncode != 0 and b'frozen' in r3.stderr, (arch,'reader frozen refusal')
        n_checks += 1
        print(f'PASS {arch}: unsupported projection and frozen expert refused (offline + reader)')
print(f'NORMAL RESULT: ALL OK ({n_checks} checks)')
