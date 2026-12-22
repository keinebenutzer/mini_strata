"""CPU regression for normal-engine folding; synthetic files, not complete models."""
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from lora_synth import gguf_bytes, fold, q8_blocks, dequant_q8, GG_STRING, GG_F32
from lora_roundtrip import parse_gguf

tool, reader = map(lambda p: str(Path(p).resolve()), sys.argv[1:3])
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
            print(f'PASS {arch}: type {ty} -> Q8_0, native reader and untouched bytes')
        out.unlink()
        bad = 'blk.0.hc_attn_down.weight'
        base.write_bytes(gguf_bytes(meta, [(bad,[256,2],12,frozen)]))
        ad.write_bytes(gguf_bytes(am, [(bad+'.lora_a',[256,2],0,a.tobytes()),(bad+'.lora_b',[2,2],0,b.tobytes())]))
        r = subprocess.run([tool,'--normal',str(base),str(ad),str(out)],capture_output=True)
        assert r.returncode != 0 and not out.exists() and b'unsupported native projection' in r.stderr
        print(f'PASS {arch}: unsupported projection rejected')
print('NORMAL RESULT: ALL OK')
