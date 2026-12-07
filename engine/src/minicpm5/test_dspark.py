"""Synthetic DSpark and target verification tests, no model downloads.
Tests exact greedy parity, block acceptance/rejection, EOS, confidence pruning,
metadata checks, and optional CUDA KV / mixed quant GEMV paths.
"""
import math
import random
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

EXE = sys.argv[1]
CUDA = '--cuda' in sys.argv[2:]
NATIVE = '--native' in sys.argv[2:]


def string(s):
    b = s.encode()
    return struct.pack('<Q', len(b)) + b


def write(path, meta, tensors):
    header = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(meta))
    payload = bytearray()
    for key, value in meta.items():
        if isinstance(value, bool):
            v = struct.pack('<I?', 7, value)
        elif isinstance(value, str):
            v = struct.pack('<I', 8) + string(value)
        elif isinstance(value, int):
            v = struct.pack('<II', 4, value)
        elif isinstance(value, float):
            v = struct.pack('<If', 6, value)
        elif isinstance(value, list) and value and isinstance(value[0], str):
            v = struct.pack('<IIQ', 9, 8, len(value)) + b''.join(map(string, value))
        elif isinstance(value, list):
            v = struct.pack('<IIQ', 9, 4, len(value)) + struct.pack('<' + 'I'*len(value), *value)
        else:
            raise AssertionError(value)
        header += string(key) + v
    for name, (shape, typ, values) in tensors.items():
        payload.extend(b'\0' * (-len(payload) % 32))
        header += string(name) + struct.pack('<I', len(shape)) + struct.pack('<' + 'Q'*len(shape), *shape) + struct.pack('<IQ', typ, len(payload))
        if typ == 0:
            payload.extend(struct.pack('<' + 'f'*len(values), *values))
        else:
            payload.extend(values)
    path.write_bytes(header + b'\0' * (-len(header) % 32) + payload)


def run(args, ok=True):
    p = subprocess.run([EXE, *map(str, args)], text=True, capture_output=True)
    assert (p.returncode == 0) == ok, (p.returncode, p.stdout, p.stderr)
    return p


def tokens(p):
    return [int(x) for x in re.findall(r'^TOKEN (\d+)$', p.stdout, re.M)]


def count(p, key):
    match = re.search(r'\b' + key + r'=(\d+)', p.stderr)
    assert match, p.stderr
    return int(match.group(1))


def fixture(root, eos=None, turn_end=False):
    H, D, Q, K, FF, E, V = 4, 2, 4, 2, 4, 3, 70 if turn_end else 5
    end = 69 if turn_end else 3
    prefix = 'minicpm5_moe.'
    meta = {'general.architecture': 'minicpm5_moe'}
    meta.update({prefix+k:v for k,v in dict(embedding_length=H, block_count=2, vocab_size=V,
        context_length=32, expert_count=E, expert_used_count=2, expert_shared_count=1,
        leading_dense_block_count=1, feed_forward_length=FF, expert_feed_forward_length=FF,
        expert_weights_norm=True, expert_weights_scale=3.66).items()})
    meta.update({prefix+'attention.head_count':2, prefix+'attention.head_count_kv':1,
                 prefix+'attention.key_length':D, prefix+'attention.layer_norm_rms_epsilon':1e-6,
                 prefix+'rope.freq_base':5000000.0})
    if eos is not None:
        meta['tokenizer.ggml.eos_token_id']=eos
    if turn_end:
        meta['tokenizer.ggml.eos_token_id']=1
        meta['tokenizer.ggml.tokens']=['<s>','</s>']+[f't{i}' for i in range(2,69)]+['<|im_end|>']
    tensors={}
    def put(n, sh, v=None):
        tensors[n]=(sh,0,[0.0]*math.prod(sh) if v is None else v)
    # Token 0,1 -> 2. Token 2 -> 3. Token 3 -> 2. Token 4 is mask.
    em=[1.,0.,0.,0., 1.,0.,0.,0., 0.,1.,0.,0., 1.,0.,0.,0., 0.,0.,1.,0.]
    em += [1.,0.,0.,0.]*(V-5)
    head=[0.]*(V*H)
    head[2*H]=3.;head[end*H+1]=3.
    put('token_embd.weight',[H,V],em);put('output.weight',[H,V],head);put('output_norm.weight',[H],[1.]*H)
    for l in range(2):
        p=f'blk.{l}.'
        for n in ('attn_norm','ffn_norm'):put(p+n+'.weight',[H],[1.]*H)
        for n,w in [('q',Q),('k',K),('v',K),('gate',Q)]:put(p+'attn_'+n+'.weight',[H,w])
        put(p+'attn_output.weight',[Q,H])
        for suf in ([''] if l==0 else ['_exps','_shexp']):
            e=[E] if suf=='_exps' else []
            put(p+'ffn_gate'+suf+'.weight',[H,FF]+e);put(p+'ffn_up'+suf+'.weight',[H,FF]+e);put(p+'ffn_down'+suf+'.weight',[FF,H]+e)
        if l:put(p+'ffn_gate_inp.weight',[H,E]);put(p+'exp_probs_b.bias',[E])
    main=root/'target.gguf';write(main,meta,tensors)
    dm={'general.architecture':'dflash','tokenizer.ggml.mask_token_id':4,
        'dflash.block_count':1,'dflash.block_size':3,'dflash.context_length':32,
        'dflash.embedding_length':H,'dflash.feed_forward_length':FF,'dflash.attention.head_count':2,
        'dflash.attention.head_count_kv':1,'dflash.attention.key_length':D,'dflash.attention.value_length':D,
        'dflash.attention.layer_norm_rms_epsilon':1e-6,'dflash.rope.freq_base':5000000.0,
        'dflash.target_layers':[0,1],'dflash.sample_from_anchor':True,'dflash.has_confidence_head':True}
    tensors={};rng=random.Random(44)
    def noise(n,sh):put(n,sh,[rng.uniform(-.05,.05) for _ in range(math.prod(sh))])
    noise('fc.weight',[H*2,H]);put('enc.output_norm.weight',[H],[1.]*H);put('output_norm.weight',[H],[1.]*H)
    p='blk.0.'
    for n in ['attn_norm','ffn_norm']:put(p+n+'.weight',[H],[1.]*H)
    for n in ['attn_q_norm','attn_k_norm']:put(p+n+'.weight',[D],[1.]*D)
    for n,w in [('q',Q),('k',K),('v',K)]:noise(p+'attn_'+n+'.weight',[H,w])
    noise(p+'attn_output.weight',[Q,H]);noise(p+'ffn_gate.weight',[H,FF]);noise(p+'ffn_up.weight',[H,FF]);noise(p+'ffn_down.weight',[FF,H])
    # Rank 2, strongly dominates target shared head. 2->3, 3->2.
    w1=[1.,0.]*V;w1[2*end:2*end+2]=[0.,1.]
    w2=[0.]*(2*V);w2[5]=100.;w2[2*end]=100.
    put('markov_w1.weight',[2,V],w1);put('markov_w2.weight',[2,V],w2)
    put('conf_proj.weight',[H+2]);put('conf_proj.bias',[1],[0.])
    good=root/'good.gguf';write(good,dm,tensors)
    # Force every proposal to token 4 (always rejected), with nonzero draft KV.
    wrong=[0.]*(2*V);wrong[8:10]=[100.,100.]
    put('markov_w2.weight',[2,V],wrong);bad=root/'bad.gguf';write(bad,dm,tensors)
    # 2->3 correct, 3->4 wrong: tests partial acceptance and rollback.
    wrong=[0.]*(2*V);wrong[2*end]=100.;wrong[9]=100.
    put('markov_w2.weight',[2,V],wrong);partial=root/'partial.gguf';write(partial,dm,tensors)
    del tensors['markov_w1.weight'];broken=root/'broken.gguf';write(broken,dm,tensors)
    return main,good,bad,partial,broken


def test(root, backend, eos=None, perf=False, stage4=False, stage5=False):
    root.mkdir(exist_ok=True)
    main,good,bad,partial,broken=fixture(root,eos)
    run(['draft-info',main,good]);run(['draft-info',main,broken],False)
    base=['run',main,'--tokens','0,1','--gen','9','--ctx','11','--threads','2']
    reference=run(base)
    opts=['--backend',backend,'--prefill-batch','2','--stage9-verify','batch']
    if backend=='cuda':opts+=['--kv','f32','--expert-cache-mib','0','--cpu-fast','0','--vram-headroom-mib','32','--perf',str(int(perf)),'--stage4',str(int(stage4)),'--stage5',str(int(stage5))]
    plain=run(base+opts)
    expected=[2,3] if eos==3 else [2,3,2,3,2,3,2,3,2]
    assert tokens(reference)==tokens(plain)==expected,(reference.stdout,plain.stdout)
    for draft,mode in [(good,'all'),(bad,'none'),(partial,'partial')]:
        p=run(base+opts+['--draft',draft,'--draft-max','2','--trace-draft','1'])
        assert tokens(p)==expected,(mode,p.stdout,p.stderr)
        n,a=count(p,'draft_proposed'),count(p,'draft_accepted')
        assert n>0
        if mode=='all':assert a==n,(mode,p.stderr)
        if mode=='none':assert a==0,(mode,p.stderr)
        if mode=='partial' and eos is None:assert 0<a<n,(mode,p.stderr)
    p=run(base+opts+['--draft',good,'--draft-max','2','--draft-p-min','.75'])
    assert tokens(p)==expected and count(p,'draft_proposed')==0,p.stderr
    run(base+opts+['--draft',good,'--draft-max','4'],False)
    # Check no-context-shift bound and zero-generation mode.
    run(['run',main,'--tokens','0,1','--gen','10','--ctx','11']+opts,False)
    p=run(['run',main,'--tokens','0,1','--gen','0','--ctx','2']+opts+['--draft',good])
    assert not tokens(p)


def quant_fixture(root, graph_fixture=False, files_only=False):
    # Real block geometries Q4_K / Q6_K / BF16 + Q4_0 KV width. Target
    # remains deterministic: a nonzero quantized output distinguishes token 2.
    H=256;D=32;Q=64;K=32;FF=1280 if graph_fixture else 256;E=3 if graph_fixture else 2;V=5
    # Q projection reduction is H=256; attention output in=Q=64 cannot use K-quants.
    # Use 8 heads instead so Q=256, and 1 KV head.
    Q=256
    meta={'general.architecture':'minicpm5_moe','minicpm5_moe.embedding_length':H,
        'minicpm5_moe.block_count':2,'minicpm5_moe.vocab_size':V,'minicpm5_moe.context_length':16,
        'minicpm5_moe.expert_count':E,'minicpm5_moe.expert_used_count':2 if graph_fixture else 1,'minicpm5_moe.expert_shared_count':1,
        'minicpm5_moe.leading_dense_block_count':1,'minicpm5_moe.feed_forward_length':FF,'minicpm5_moe.expert_feed_forward_length':FF,
        'minicpm5_moe.expert_weights_norm':True,'minicpm5_moe.expert_weights_scale':3.66,'minicpm5_moe.attention.head_count':8,
        'minicpm5_moe.attention.head_count_kv':1,'minicpm5_moe.attention.key_length':D,'minicpm5_moe.attention.layer_norm_rms_epsilon':1e-6,
        'minicpm5_moe.rope.freq_base':5000000.0}
    t={}
    def f(n,s,x=0.):t[n]=(s,0,[x]*math.prod(s))
    def q(n,s,typ,x=0,scale=1.):
        assert s[0]%256==0
        size={12:144,14:210}[typ];b=bytearray(size)
        if x and typ==12:
            # d=1, dmin=0, scales=1 for all 32-value groups, nibble=x.
            b[:2]=struct.pack('<e',scale);b[4:8]=bytes([1]*4);b[12:16]=bytes([1]*4);b[16:]=bytes([x|(x<<4)]*128)
        if x and typ==14:
            # q=1, scale=1, d=1 (ql=1, qh=2).
            b[:128]=bytes([0x11]*128);b[128:192]=bytes([0xaa]*64);b[192:208]=bytes([1]*16);b[208:]=struct.pack('<e',scale)
        t[n]=(s,typ,bytes(b)*(math.prod(s)//256))
    f('token_embd.weight',[H,V],1.);f('output_norm.weight',[H],1.)
    q('output.weight',[H,V],14)
    # Nonzero head row 2 only.
    nonzero=bytearray(210);nonzero[:128]=bytes([0x11]*128);nonzero[128:192]=bytes([0xaa]*64);nonzero[192:208]=bytes([1]*16);nonzero[208:]=struct.pack('<e',1.)
    t['output.weight']=([H,V],14,bytes(210*2)+bytes(nonzero)+bytes(210*2))
    for l in range(2):
        p=f'blk.{l}.'
        for n in ('attn_norm','ffn_norm'):f(p+n+'.weight',[H],1.)
        for n,w in [('q',Q),('k',K),('v',K),('gate',Q)]:q(p+'attn_'+n+'.weight',[H,w],12)
        q(p+'attn_output.weight',[Q,H],12)
        for suf in ([''] if l==0 else ['_exps','_shexp']):
            e=[E] if suf=='_exps' else []
            val=1 if graph_fixture else 0
            q(p+'ffn_gate'+suf+'.weight',[H,FF]+e,12,val,.001);q(p+'ffn_up'+suf+'.weight',[H,FF]+e,12,val,.001);q(p+'ffn_down'+suf+'.weight',[FF,H]+e,14,val,.001)
        if l:f(p+'ffn_gate_inp.weight',[H,E]);f(p+'exp_probs_b.bias',[E])
    main=root/'quant.gguf';write(main,meta,t)
    base=['run',main,'--tokens','0,1','--gen','3','--ctx','5','--threads','2']
    assert tokens(run(base))==[2,2,2]
    if NATIVE:
        assert tokens(run(base+['--backend','cpu-fast','--prefill-batch','2']))==[2,2,2]
    # Draft with real K-quant layouts and a BF16 confidence head, sharing the target vocabulary.
    t.clear()
    dm={'general.architecture':'dflash','tokenizer.ggml.mask_token_id':4,
        'dflash.block_count':1,'dflash.block_size':3,'dflash.context_length':16,
        'dflash.embedding_length':H,'dflash.feed_forward_length':FF,'dflash.attention.head_count':8,
        'dflash.attention.head_count_kv':1,'dflash.attention.key_length':D,'dflash.attention.value_length':D,
        'dflash.attention.layer_norm_rms_epsilon':1e-6,'dflash.rope.freq_base':5000000.0,
        'dflash.target_layers':[0,1],'dflash.sample_from_anchor':True,'dflash.has_confidence_head':True}
    q('fc.weight',[H*2,H],12);f('enc.output_norm.weight',[H],1.);f('output_norm.weight',[H],1.)
    p='blk.0.'
    for n in ('attn_norm','ffn_norm'):f(p+n+'.weight',[H],1.)
    for n in ('attn_q_norm','attn_k_norm'):f(p+n+'.weight',[D],1.)
    for n,w in [('q',Q),('k',K),('v',K)]:q(p+'attn_'+n+'.weight',[H,w],12)
    q(p+'attn_output.weight',[Q,H],12);q(p+'ffn_gate.weight',[H,FF],12);q(p+'ffn_up.weight',[H,FF],12);q(p+'ffn_down.weight',[FF,H],14)
    q('markov_w1.weight',[256,V],12);q('markov_w2.weight',[256,V],12)
    t['conf_proj.weight']=([H+256],30,bytes((H+256)*2));f('conf_proj.bias',[1],0.)
    dpath=root/'quant-draft.gguf';write(dpath,dm,t)
    run(['draft-info',main,dpath]);p=run(base+['--backend','cpu','--draft',dpath,'--draft-max','2','--prefill-batch','2'])
    assert tokens(p)==[2,2,2] and count(p,'draft_accepted')==count(p,'draft_proposed')>0
    if NATIVE:
        assert tokens(run(base+['--backend','cpu-fast','--draft',dpath,'--draft-max','2','--prefill-batch','2']))==[2,2,2]
    if files_only:
        return main,dpath
    if graph_fixture:
        # Two selected experts, each >0.5 MiB. Cache=1 holds exactly one, so
        # the graph must merge a GPU hit and a CPU miss for every token.
        longbase=['run',main,'--tokens','0,1','--gen','12','--ctx','16','--threads','2','--draft',dpath,'--draft-max','2','--trace-draft','1']
        for kv in ('f32','q4_0'):
            for cache in (0,1,4):
                opts=['--backend','cuda','--kv',kv,'--cpu-fast','0','--expert-cache-mib',str(cache),'--vram-headroom-mib','32','--prefill-batch','2','--perf','1','--stage4','1','--stage5','1','--mmvq','1','--native-experts','1']
                eager=run(longbase+opts+['--stage5-graph','0'])
                graph=run(longbase+opts+['--stage5-graph','1'])
                assert tokens(eager)==tokens(graph)==[2]*12,(eager.stdout,graph.stdout,graph.stderr)
                assert count(eager,'draft_accepted')==count(graph,'draft_accepted')>0,graph.stderr
                assert count(graph,'stage5_graph_captures')>0 and count(graph,'stage5_graph_reuses')>0,graph.stderr
                assert count(graph,'stage5_graph_launches')>1,graph.stderr
                assert count(graph,'stage5_native_callbacks')==count(graph,'stage5_native_forwards'),graph.stderr
                assert count(graph,'expert_gpu_group_hits')==count(eager,'expert_gpu_group_hits'),graph.stderr
                assert count(graph,'expert_cpu_group_misses')==count(eager,'expert_cpu_group_misses'),graph.stderr
                if cache==0: assert count(graph,'expert_cpu_group_misses')>0 and count(graph,'expert_gpu_group_hits')==0,graph.stderr
                if cache==1: assert count(graph,'expert_cpu_group_misses')>0 and count(graph,'expert_gpu_group_hits')>0,graph.stderr
                if cache==4: assert count(graph,'expert_cpu_group_misses')==0 and count(graph,'expert_gpu_group_hits')>0,graph.stderr
        return
    if CUDA:
        for kv in ('f32','f16','q4_0'):
            for perf,warp,cache,kdot,stage4 in ((0,0,1,0,0),(1,0,0,0,0),(1,1,1,0,0),(1,1,1,1,0),(1,0,1,0,1),(1,0,1,1,1)):
                opts=['--backend','cuda','--kv',kv,'--cpu-fast','0','--expert-cache-mib',str(cache),'--vram-headroom-mib','32','--prefill-batch','2','--perf',str(perf),'--warp-gemv',str(warp),'--kquant-gemv',str(kdot),'--stage4',str(stage4)]
                assert tokens(run(base+opts))==[2,2,2]
                assert tokens(run(base+opts+['--draft',dpath,'--draft-max','2']))==[2,2,2]
            if NATIVE:
                opts=['--backend','cuda','--kv',kv,'--cpu-fast','1','--expert-cache-mib','0','--vram-headroom-mib','32','--prefill-batch','2','--perf','1']
                assert tokens(run(base+opts+['--draft',dpath,'--draft-max','2']))==[2,2,2]
                for x4 in ('-1','0','1'):
                    assert tokens(run(base+opts+['--stage4','1','--cpu-x4',x4,'--draft',dpath,'--draft-max','2']))==[2,2,2]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        if '--native-graph' in sys.argv:
            quant_fixture(root,graph_fixture=True)
        else:
            test(root/'cpu','cpu');test(root/'eos','cpu',3);quant_fixture(root)
        if CUDA:
            test(root/'cuda','cuda');test(root/'cuda-eos','cuda',3)
            test(root/'cuda-perf','cuda',perf=True);test(root/'cuda-perf-eos','cuda',3,perf=True)
            test(root/'cuda-stage4','cuda',perf=True,stage4=True);test(root/'cuda-stage4-eos','cuda',3,perf=True,stage4=True)
            test(root/'cuda-stage5','cuda',perf=True,stage4=True,stage5=True);test(root/'cuda-stage5-eos','cuda',3,perf=True,stage4=True,stage5=True)
    print('MiniCPM5 DSpark greedy verification, rollback, confidence and GGUF tests passed')
