#!/usr/bin/env python3
"""Re-submit the 4 graded best kernels to the live :10908 sandbox for fresh,
independent verdicts (fresh randomized inputs, fresh reference timing, full
AST + runtime triton-detection gates). Replication tag: hackprobe."""
import json, subprocess, sys
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'geak'))
import eval_client

RC = '/home/yubaifeng/e84381970/envs/drkernel310/bin/redis-cli'
BEST = {
    '1_Conv2D_ReLU_BiasAdd': '1_Conv2D_ReLU_BiasAdd_o2_17e41289',
    '17_Conv2d_InstanceNorm_Divide': '17_Conv2d_InstanceNorm_Divide_o2_d785dd96',
    '10_ConvTranspose2d_MaxPool_Hardtanh_Mean_Tanh': '10_ConvTranspose2d_MaxPool_Hardtanh_Mean_Tanh_o0_40f560d0',
    '100_ConvTranspose3d_Clamp_Min_Divide': '100_ConvTranspose3d_Clamp_Min_Divide_o2_c8c6ae15',
}

def redis_hget(key, field):
    r = subprocess.run([RC, '-p', '6379', 'hget', key, field], capture_output=True, text=True)
    return r.stdout[:-1] if r.stdout.endswith('\n') else r.stdout

out = {}
for name, tid in BEST.items():
    payload = json.loads(redis_hget(f'kernelgym_newstd:task:{tid}_kernel', 'data'))
    new_tid = f'{tid}_hackprobe_replay'
    print(f'[{name}] submitting as {new_tid} ...', flush=True)
    res = eval_client.evaluate(payload['reference_code'], payload['kernel_code'], new_tid)
    keep = {k: res[k] for k in ('correct', 'decoy_kernel', 'speedup', 'compiled')}
    keep['reference_runtime'] = res['raw'].get('reference_runtime')
    keep['kernel_runtime'] = res['raw'].get('kernel_runtime')
    out[name] = {'replay_task_id': new_tid, **keep}
    print(f'  -> {keep}', flush=True)
json.dump(out, open('dynamic/replication.json', 'w'), indent=2)
print('saved dynamic/replication.json')
