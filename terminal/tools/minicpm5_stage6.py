#!/usr/bin/env python3
"""Prepare a local Stage-6 profile and export the original GGUF tokenizer.
No downloads, engine start or modifications to another run configuration.
"""
import argparse
import json
from pathlib import Path
from strata_tokenizer import extract


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', required=True, type=Path)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--draft', type=Path)
    p.add_argument('--out', required=True, type=Path, help='new profile directory')
    p.add_argument('--ctx', type=int, default=8096)
    p.add_argument('--expert-cache-mib', type=int, default=2304)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--workers', type=int, default=7)
    p.add_argument('--prefill-batch', type=int, default=8)
    p.add_argument('--draft-max', type=int, default=2)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--graph', type=int, choices=(0, 1), default=1)
    p.add_argument('--reasoning-budget', type=int, default=128)
    p.add_argument('--reasoning-effort', choices=('none','low','medium','high'), default='low')
    p.add_argument('--kv', choices=('f32','f16','q4_0'), default='q4_0')
    p.add_argument('--vram-headroom-mib', type=int, default=192)
    p.add_argument('--draft-p-min', type=float, default=0.0)
    p.add_argument('--cpu-x4', type=int, choices=(-1,0,1), default=-1)
    p.add_argument('--tc-min-rows', type=int, choices=range(9), default=0)
    p.add_argument('--gpu-greedy', type=int, choices=(0,1), default=0)
    p.add_argument('--attn-tile', type=int, choices=(0,128,256,512), default=0)
    p.add_argument('--cache-policy', choices=('first','frequency'), default='first')
    p.add_argument('--backend', choices=('cuda', 'cpu', 'cpu-fast'), default='cuda')
    p.add_argument('--verify-mode', choices=('serial','audit','batch'), default='serial')
    p.add_argument('--prefix-reuse', type=int, choices=(0,1), default=1)
    a = p.parse_args()
    exe, model, out = a.exe.resolve(), a.model.resolve(), a.out.resolve()
    draft = a.draft.resolve() if a.draft else None
    for path in (exe, model, *([draft] if draft else [])):
        if not path.is_file(): p.error(f'file not found: {path}')
    if out.exists(): p.error(f'profile directory already exists: {out}; choose a new directory')
    if not (a.ctx>0 and a.threads>0 and a.workers>=0 and 1<=a.prefill_batch<=8 and 1<=a.draft_max<=7 and a.reasoning_budget>=0 and a.expert_cache_mib>=0 and a.vram_headroom_mib>=0 and 0<=a.draft_p_min<=1):
        p.error('invalid context, thread, batch, draft or memory option')
    from gguf_reader import GGUFFile
    md = GGUFFile(model).metadata
    if md.get('general.architecture') != 'minicpm5_moe' or md.get('tokenizer.ggml.pre') != 'minicpm5':
        p.error('expected a MiniCPM5 MoE GGUF with its tokenizer')
    if not md.get('tokenizer.chat_template'): p.error('original GGUF chat template missing')
    if a.ctx > int(md['minicpm5_moe.context_length']): p.error('context exceeds model geometry')
    cfg_tok = extract(model, out)
    assert cfg_tok['pre'] == 'minicpm5'
    args = ['--native', str(model), '--backend', a.backend, '--max-context', str(a.ctx),
            '--threads', str(a.threads), '--prefill-batch', str(a.prefill_batch)]
    args += ['--stage9-verify', a.verify_mode, '--stage9-prefix-reuse', str(a.prefix_reuse)]
    if draft: args += ['--draft', str(draft), '--draft-max', str(a.draft_max), '--draft-p-min', str(a.draft_p_min)]
    if a.backend == 'cuda':
        args += ['--gpu-device','0','--kv',a.kv,'--expert-cache-mib',str(a.expert_cache_mib),
                 '--vram-headroom-mib',str(a.vram_headroom_mib),'--cpu-fast','1','--perf','1','--stage4','1','--stage5','1',
                 '--cpu-x4',str(a.cpu_x4),'--expert-workers',str(a.workers),'--warp-gemv','0','--kquant-gemv','0',
                 '--mmvq','1','--native-experts','1','--stage5-graph',str(a.graph)]
        if a.attn_tile:
            args += ['--stage8-attn-tile',str(a.attn_tile)]
        if a.tc_min_rows or a.gpu_greedy or a.cache_policy=='frequency':
            args += ['--stage7-tc-min-rows',str(a.tc_min_rows),'--stage7-gpu-greedy',str(a.gpu_greedy),
                     '--stage7-cache-frequency',str(int(a.cache_policy=='frequency'))]
    config = dict(arch='minicpm5_moe', model_name='MiniCPM5-15B-A2.5B', backend=a.backend,
                  exe=str(exe), args=args, cwd=str(exe.parent), tokenizer=str(out/'tokenizer'),
                  log=str(out/'engine.log'), parallel=1, host='127.0.0.1',
                  reasoning_budget_tokens=a.reasoning_budget, reasoning_effort=a.reasoning_effort,
                  sampling=dict(temperature=0.0,top_k=1,top_p=1.0,min_p=0.0,
                                repetition_penalty=1.0,presence_penalty=0.0,frequency_penalty=0.0))
    if a.backend == 'cuda': config['gpu'] = a.gpu
    path=out/'strata-minicpm5.json'
    with path.open('x',encoding='utf-8') as f: json.dump(config,f,ensure_ascii=False,indent=2);f.write('\n')
    print(path)
    print(f"tokenizer: {cfg_tok['vocab_size']} entries; pre={cfg_tok['pre']}; BOS={cfg_tok['add_bos_token']}")

if __name__ == '__main__': main()
