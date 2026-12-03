"""Make an evaluation-only copy of an s3prl downstream checkpoint: drops the optimizer and scheduler state, which
`run_downstream.py -m evaluate` never reads (they are loaded only when training resumes). Model weights, Args, Config,
Step and Epoch are kept unchanged.   Usage: python scripts/strip_checkpoint.py IN.ckpt OUT.ckpt"""
import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location='cpu', weights_only=False)
dropped = [k for k in ('Optimizer', 'Scheduler') if ck.pop(k, None) is not None]
torch.save(ck, dst)
print(f'{src} -> {dst}: kept {sorted(ck)}; dropped {dropped}')
