"""Independent, deterministic tiny GGUF and reference forward test (stdlib only)."""
import math
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def test(exe, root, fused, mixed=False):
    rng = random.Random(183)
    H, D, Q, K, F, E, V = 4, 2, 4, 2, 16384 if mixed else 4, 3, 5
    prefix = 'minicpm5_moe.'
    meta = {'general.architecture': (8, 'minicpm5_moe')}
    for key, value in {'embedding_length': H, 'block_count': 2, 'attention.head_count': 2,
                       'attention.head_count_kv': 1, 'attention.key_length': D, 'vocab_size': V,
                       'context_length': 16, 'expert_count': E, 'expert_used_count': 2,
                       'expert_shared_count': 1, 'leading_dense_block_count': 1,
                       'feed_forward_length': F, 'expert_feed_forward_length': F}.items():
        meta[prefix+key] = (4, value)
    for key, value in {'attention.layer_norm_rms_epsilon': 1e-6, 'expert_weights_scale': 3.66,
                       'rope.freq_base': 5000000.0}.items():
        meta[prefix+key] = (6, value)
    meta[prefix+'expert_weights_norm'] = (7, True)
    tensors = {}
    def make(name, shape, values=None):
        if values is None:
            scale=0.01 if mixed and 'ffn_' in name and ('_gate.' in name or '_up.' in name or '_down.' in name or '_exps.' in name or '_shexp.' in name) else 0.4
            values = [rng.uniform(-scale,scale) for _ in range(math.prod(shape))]
        values = list(struct.unpack('<'+'f'*len(values), struct.pack('<'+'f'*len(values), *values)))
        tensors[name] = (shape, values)
        return values
    make('token_embd.weight', [H,V]); make('output_norm.weight', [H], [1,.9,1.1,.8])
    if not fused: make('output.weight',[H,V])
    for l in range(2):
        p = f'blk.{l}.'
        make(p+'attn_norm.weight',[H],[1,.8,1.2,.9]); make(p+'ffn_norm.weight',[H],[.8,1.1,.9,1])
        for name, width in [('q',Q),('k',K),('v',K),('gate',Q)]: make(p+'attn_'+name+'.weight',[H,width])
        make(p+'attn_output.weight',[Q,H])
        for suffix in ([''] if l==0 else ['_exps','_shexp']):
            ex = [E] if suffix=='_exps' else []
            for name in ['gate','up','down']: make(p+'ffn_'+name+suffix+'.weight',([F,H] if name=='down' else [H,F])+ex)
        if l:
            make(p+'ffn_gate_inp.weight',[H,E]); make(p+'exp_probs_b.bias',[E],[-2.,0.,2.] if mixed else [-.7,.1,.7])
    def data(n): return tensors[n][1]
    def mat(n,x,e=0):
        shape,a=tensors[n]; ins,outs=shape[:2]; offset=e*ins*outs
        return [sum(a[offset+i*ins+j]*x[j] for j in range(ins)) for i in range(outs)]
    def rms(x,w):
        s=math.sqrt(sum(a*a for a in x)/len(x)+1e-6)
        return [a*b/s for a,b in zip(x,w)]
    def sig(x): return 1/(1+math.exp(-x))
    def add(a,b): return [x+y for x,y in zip(a,b)]
    def ff(p,s,x,e=0):
        a=mat(p+'ffn_gate'+s+'.weight',x,e); b=mat(p+'ffn_up'+s+'.weight',x,e)
        return mat(p+'ffn_down'+s+'.weight',[v*sig(v)*u for v,u in zip(a,b)],e)
    def rope(x,pos):
        c,s=math.cos(pos),math.sin(pos)
        return [z for i in range(0,len(x),2) for z in (x[i]*c-x[i+1]*s,x[i]*s+x[i+1]*c)]
    cache=[[],[]]
    for pos,token in enumerate([1,3]):
        h=data('token_embd.weight')[token*H:(token+1)*H]
        for l in range(2):
            p=f'blk.{l}.'; x=rms(h,data(p+'attn_norm.weight'))
            q=rope(mat(p+'attn_q.weight',x),pos); k=rope(mat(p+'attn_k.weight',x),pos)
            v=mat(p+'attn_v.weight',x); gate=mat(p+'attn_gate.weight',x); cache[l].append((k,v))
            att=[]
            for head in range(2):
                scores=[sum(q[head*D+j]*kk[j] for j in range(D))/math.sqrt(D) for kk,vv in cache[l]]
                weights=[math.exp(t-max(scores)) for t in scores]; total=sum(weights)
                att.extend(sum(w*vv[j] for w,(kk,vv) in zip(weights,cache[l]))/total for j in range(D))
            h=add(h,mat(p+'attn_output.weight',[a*sig(b) for a,b in zip(att,gate)]))
            z=rms(h,data(p+'ffn_norm.weight'))
            if not l: h=add(h,ff(p,'',z))
            else:
                prob=list(map(sig,mat(p+'ffn_gate_inp.weight',z))); bias=data(p+'exp_probs_b.bias')
                ids=sorted(range(E),key=lambda i: -(prob[i]+bias[i]))[:2]
                total=sum(prob[i] for i in ids); mix=ff(p,'_shexp',z)
                for i in ids: mix=add(mix,[a*prob[i]/total*3.66 for a in ff(p,'_exps',z,i)])
                h=add(h,mix)
        expected=mat('token_embd.weight' if fused else 'output.weight',rms(h,data('output_norm.weight')))
    if fused:
        for l in range(2):
            p=f'blk.{l}.'; combined=[]
            for name in ['q','k','v']: combined.extend(tensors.pop(p+'attn_'+name+'.weight')[1])
            tensors[p+'attn_qkv.weight']=([H,Q+2*K],combined)
    def string(s):
        b=s.encode();return struct.pack('<Q',len(b))+b
    def write(path):
        header=b'GGUF'+struct.pack('<IQQ',3,len(tensors),len(meta)); payload=bytearray()
        for key,(typ,value) in meta.items():
            header+=string(key)+struct.pack('<I',typ)+(string(value) if typ==8 else struct.pack({4:'<I',6:'<f',7:'<?'}[typ],value))
        for name,(shape,values) in tensors.items():
            payload.extend(b'\0'*(-len(payload)%32))
            header+=string(name)+struct.pack('<I',len(shape))+struct.pack('<'+'Q'*len(shape),*shape)+struct.pack('<IQ',0,len(payload))
            payload.extend(struct.pack('<'+'f'*len(values),*values))
        path.write_bytes(header+b'\0'*(-len(header)%32)+payload)
    model=root/('mixed.gguf' if mixed else 'fused.gguf' if fused else 'separate.gguf'); out=model.with_suffix('.logits');write(model)
    subprocess.run([exe,'info',str(model)],check=True)
    subprocess.run([exe,'run',str(model),'--tokens','1,3','--gen','2','--ctx','4','--threads','2','--logits-out',str(out)],check=True)
    actual=struct.unpack('<'+'f'*V,out.read_bytes())
    assert max(abs(a-b) for a,b in zip(actual,expected)) < 2e-5, (actual,expected)
    # The new layer-major batch forward must agree with the independent oracle,
    # including nonzero attention, router and shared/routed experts.
    batch_out=model.with_suffix('.batch.logits')
    subprocess.run([exe,'run',str(model),'--tokens','1,3','--gen','2','--ctx','4','--threads','2','--backend','cpu','--prefill-batch','2','--logits-out',str(batch_out)],check=True)
    batch_actual=struct.unpack('<'+'f'*V,batch_out.read_bytes())
    assert max(abs(a-b) for a,b in zip(batch_actual,expected)) < 2e-5, (batch_actual,expected)
    if '--cuda' in sys.argv:
        # Exact Stage-2 control, then optimized all-CPU and cached GPU experts.
        # The large fixture admits one expert of the two active experts at 1 MiB.
        for perf,cache,warp,stage4,stage5 in [(0,1,0,0,0),(1,0,0,0,0),(1,1,0,0,0),(1,1,1,0,0),(1,0,0,1,0),(1,1,0,1,0),(1,0,0,1,1),(1,1,0,1,1)]:
            gpu_out=model.with_suffix(f'.gpu-{perf}-{cache}-{warp}-{stage4}-{stage5}.logits')
            args=[exe,'run',str(model),'--tokens','1,3','--gen','2','--ctx','4','--threads','2','--backend','cuda','--prefill-batch','2','--kv','f32','--expert-cache-mib',str(cache),'--cpu-fast','0','--vram-headroom-mib','32','--perf',str(perf),'--warp-gemv',str(warp),'--stage4',str(stage4),'--stage5',str(stage5),'--logits-out',str(gpu_out)]
            result=subprocess.run(args,check=True,text=True,capture_output=True)
            gpu_actual=struct.unpack('<'+'f'*V,gpu_out.read_bytes())
            assert max(abs(a-b) for a,b in zip(gpu_actual,expected)) < 2e-4, (gpu_actual,expected,result.stderr)
            if perf:
                assert 'perf_device_attention=' in result.stderr and 'perf_fused_ffns=' in result.stderr,result.stderr
                if mixed and cache==1:
                    import re
                    assert int(re.search(r'perf_gpu_jobs=(\d+)',result.stderr)[1])>0,result.stderr
                    assert int(re.search(r'perf_cpu_jobs=(\d+)',result.stderr)[1])>0,result.stderr
                    if stage4: assert int(re.search(r'stage4_grouped_rounds=(\d+)',result.stderr)[1])>0,result.stderr
                if stage5:
                    import re
                    assert int(re.search(r'stage5_resident_layers=(\d+)',result.stderr)[1])>0,result.stderr
                    assert int(re.search(r'stage5_mailboxes=(\d+)',result.stderr)[1])>0,result.stderr
                if stage4 and not stage5:
                    import re
                    assert int(re.search(r'stage4_fused_layers=(\d+)',result.stderr)[1])>0,result.stderr
                    assert int(re.search(r'stage4_shared_overlap=(\d+)',result.stderr)[1])>0,result.stderr

    result=subprocess.run([exe,'run',str(model),'--tokens','1,3','--gen','3','--ctx','4'],capture_output=True)
    assert result.returncode!=0
    # Loader must reject a missing required tensor.
    del tensors['blk.1.exp_probs_b.bias']; bad=root/'bad.gguf';write(bad)
    result=subprocess.run([exe,'info',str(bad)],capture_output=True)
    assert result.returncode!=0 and b'exp_probs_b.bias' in result.stderr

with tempfile.TemporaryDirectory() as d:
    test(sys.argv[1],Path(d),False)
    test(sys.argv[1],Path(d),True)
    if "--cuda" in sys.argv: test(sys.argv[1],Path(d),False,mixed=True)
print('MiniCPM5 synthetic forward tests passed')
