"""CPU regression for normal-engine folding; synthetic files, not complete models.

Both doors are compared on the same base + adapter: the offline fold (lora_gguf_patch --normal,
written to out.gguf and read back by the native reader) and the runtime fold (the artifact reader's
GgufFile::apply_lora, dumped by lora_reader_test).  Tolerance contract: exact for F32 targets,
Q8_0 rounding tolerance otherwise (the largest |f16 scale| over the reference blocks, times 0.6 -
the same yardstick lora_roundtrip.py uses).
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


rng = np.random.default_rng(42)
with tempfile.TemporaryDirectory() as d:
    p = Path(d)
    for arch in ('qwen35moe', 'qwen4exp'):
        meta = [('general.architecture', GG_STRING, arch)]
        target = 'blk.0.attn_q.weight'
        expert = 'blk.0.ffn_up_exps.weight'
        other = 'blk.0.attn_k.weight'
        a = rng.normal(0, .1, 512).astype('<f4')
        b = rng.normal(0, .1, 4).astype('<f4')
        frozen = bytes(288)
        dmp = p / 'reader.dump'
        for ty, raw, original in [(12, bytes(288), np.zeros(512, dtype='<f4')),
                                  (1, (w := rng.normal(0,.3,512).astype('<f2')).tobytes(), w.astype('<f4')),
                                  (8, (q := q8_blocks(rng.normal(0,.3,512).astype('<f4'))), dequant_q8(q))]:
            base, ad, out = [p / (x + '.gguf') for x in ('base','ad','out')]
            out.unlink(missing_ok=True)
            base.write_bytes(gguf_bytes(meta, [(target,[256,2],ty,raw),(expert,[256,2,1],12,frozen),(other,[256,2],12,frozen)]))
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
        print(f'PASS {arch}: unsupported projection and frozen expert refused (offline + reader)')
print('NORMAL RESULT: ALL OK')