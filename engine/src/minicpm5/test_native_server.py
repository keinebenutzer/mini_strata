"""Exercise the resident native process, including cross-request KV rollback.
No external model or Python HTTP server required. GPU mode also replays graphs
across two requests with mixed CPU/GPU experts.
"""
import subprocess
import sys
import tempfile
from pathlib import Path
from test_dspark import fixture, quant_fixture

EXE = sys.argv[1]

def check(main, draft, opts, ctx, expected):
    p = subprocess.Popen([EXE, '--serve', '--native', str(main), '--ctx', str(ctx),
                          '--threads', '2', '--prefill-batch', '2', '--draft', str(draft),
                          '--draft-max', '2', '--stage9-verify', 'batch', *opts], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    def send(line):
        p.stdin.write(line + '\n'); p.stdin.flush()
    def read():
        line = p.stdout.readline()
        assert line, 'unexpected EOF'
        return line.strip()
    def gen(cmd):
        send(cmd); out = []; reused = None
        while True:
            line = read()
            if line.startswith('T '): out.append(int(line.split()[1]))
            elif line.startswith('RESUME '): reused = int(line.split()[1])
            elif line.startswith('DONE '):
                done = line.split(); assert int(done[1]) == len(out)
                assert int(done[8]) == reused
                return out, done
            else: assert line.startswith('PP '), line
    try:
        assert read().startswith('INFO arch=minicpm5_moe ')
        assert read() == f'READY {ctx} stop hold'
        out, d = gen('GEN 9 0,1'); assert out == expected and d[8] == '0', (out,d)
        # Same prompt, then divergent suffix. Last prompt token is always
        # recomputed so that no cached logits from another request are reused.
        out, d = gen('GEN 9 temperature=0 top_k=1 0,1'); assert out == expected and d[8] == '1', (out,d)
        out, d = gen('GEN 2 0,3'); assert len(out) == 2 and d[8] == '1'
        fresh, d = gen('GEN 2 cache_prompt=0 0,3'); assert fresh == out and d[8] == '0'
        out, d = gen('GEN 9 hold=2:4 0,1'); assert len(out)==2 and d[5]=='hold', (out,d)
        out, d = gen('GEN 3 temperature=0.5 top_k=1 seed=123 0,1'); assert out==expected[:3] and d[6:8]==['0','0']
        out, d = gen('GEN 0 prefill=1 ckpt=0 0,1'); assert not out
        out, d = gen('GEN 2 0,1'); assert out==expected[:2] and d[8]=='0'
        send(f'GEN {ctx} 0,1'); assert read().startswith('ERR ')
        send('GEN 2 badkey=1 0,1'); assert read().startswith('ERR ')
        send('RESET'); assert read()=='OK RESET'
        out, d = gen('GEN 2 0,1'); assert out==expected[:2] and d[8]=='0'
        send('QUIT'); p.stdin.close(); rc=p.wait(timeout=30)
        log=p.stderr.read(); assert rc==0,log
        if '--stage8-attn-tile' in opts:
            assert 'cuda_stage8_attn_tile=256' in log, log
        if '--stage5-graph' in opts:
            assert 'stage5_graph_captured' in log, log
            assert 'stage5_graph_reuses=' in log, log
        if '--stage7-gpu-greedy' in opts:
            import re
            assert any(int(x)>0 for x in re.findall(r'stage7_gpu_picks_total=(\d+)',log)),log
            assert 'stage7_tc_enqueues_total=' in log,log
            assert 'stage7_cache_placed=1 ' in log,log
            assert 'stage7_rebuild_prompt tokens=2' in log,log
    finally:
        if p.poll() is None: p.kill(); p.wait()
        p.stdout.close();p.stderr.close()

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    if '--native-graph' in sys.argv:
        main,draft=quant_fixture(root,graph_fixture=True,files_only=True)
        opts=['--backend','cuda','--kv','q4_0','--cpu-fast','0','--expert-cache-mib','1',
              '--vram-headroom-mib','32','--perf','1','--stage4','1','--stage5','1','--mmvq','1',
              '--native-experts','1','--stage5-graph','1']
        if '--stage8' in sys.argv:
            opts+=['--stage8-attn-tile','256']
        if '--stage7' in sys.argv:
            opts+=['--stage7-tc-min-rows','2','--stage7-gpu-greedy','1','--stage7-cache-frequency','1']
        check(main,draft,opts,16,[2]*9)
    else:
        main,good,bad,partial,_=fixture(root)
        for draft in (good,bad,partial): check(main,draft,['--backend','cpu'],32,[2,3,2,3,2,3,2,3,2])
print('MiniCPM5 native server: persistent requests, divergence, DSpark, hold and sampling passed')
