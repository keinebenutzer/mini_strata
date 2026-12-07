"""EOG beyond the sampled vocabulary, serial/batch audit, and request reset."""
import subprocess
import sys
import tempfile
from pathlib import Path
from test_dspark import fixture

EXE=sys.argv[1]
opts=['--backend','cpu']
if '--cuda' in sys.argv:
    opts=['--backend','cuda','--kv','f32','--expert-cache-mib','0',
          '--cpu-fast','0','--vram-headroom-mib','32']

def check(main, draft, mode, reuse):
    args=[EXE,'--serve','--native',str(main),'--ctx','32','--threads','2',
          '--stage9-verify',mode,'--stage9-prefix-reuse',str(reuse),*opts]
    if draft: args+=['--draft',str(draft),'--draft-max','2']
    # Finite scripted requests avoid blocking on stderr from an interactive pipe.
    cmds=['GEN 9 0,1','GEN 9 0,1','GEN 9 cache_prompt=0 0,1',
          'GEN 4 ignore_eos=1 0,1','GEN 9 0,1','QUIT']
    p=subprocess.run(args,input='\n'.join(cmds)+'\n',text=True,capture_output=True,timeout=60)
    assert p.returncode==0,(p.stdout,p.stderr)
    assert 'eog_ids=1,69' in p.stdout,p.stdout
    # Input reader treats piped STOP specially, but never cancels on GEN/QUIT.
    rows=[];ids=[]
    for line in p.stdout.splitlines():
        if line.startswith('T '): ids.append(int(line.split()[1]))
        if line.startswith('DONE '): rows.append((ids,line.split()));ids=[]
    assert len(rows)==5,(p.stdout,p.stderr)
    for i,(ids,done) in enumerate(rows):
        assert ids==([2,69,2,69] if i==3 else [2,69]),(ids,done,p.stderr)
        assert done[5]==('length' if i==3 else 'stop'),done
        if not reuse or i in (0,2): assert done[8]=='0',done
    if reuse: assert rows[1][1][8]=='1',rows
    if mode=='audit' and draft:
        assert ('audit_rows=2 audit_mismatches=0' if draft.name != 'bad.gguf' else 'audit_rows=1 audit_mismatches=0') in p.stderr,p.stderr
    return rows

with tempfile.TemporaryDirectory() as tmp:
    main,good,bad,partial,_=fixture(Path(tmp),turn_end=True)
    check(main,None,'serial',1)
    for mode in ('serial','audit','batch'):
        for draft in (good,bad,partial): check(main,draft,mode,1)
    check(main,good,'serial',0)
print('Stage 9: both EOGs, accept/reject, serial/audit/batch and prefix reuse passed')
