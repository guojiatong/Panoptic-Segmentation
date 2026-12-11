"""Download official ImageNet-22K Swin-T and reproduce the team's D2 conversion."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import torch

WORK = Path(os.environ['JOINT_WORK'])
URL = 'https://github.com/SwinTransformer/storage/releases/download/v1.0.8/swin_tiny_patch4_window7_224_22k.pth'
source = WORK / 'checkpoints/swin_tiny_patch4_window7_224_22k.pth'
target = source.with_suffix('.pkl')
partial = source.with_suffix('.pth.part')
audit_path = WORK / 'manifests/imagenet_initialization.json'
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()
if source.is_file() and target.is_file() and audit_path.is_file():
    existing = json.loads(audit_path.read_text())
    assert sha(source) == existing['source_sha256']
    assert sha(target) == existing['converted_sha256']
    print('Existing official ImageNet checkpoint and conversion: SHA256 PASS', flush=True)
    raise SystemExit(0)
if not source.exists():
    subprocess.run(['curl', '--fail', '--location', '--retry', '5', '--continue-at', '-',
                    '--output', str(partial), URL], check=True)
    partial.replace(source)
state = torch.load(source, map_location='cpu', weights_only=True)['model']
assert tuple(state['patch_embed.proj.weight'].shape) == (96, 3, 4, 4)
with target.with_suffix('.pkl.part').open('wb') as stream:
    pickle.dump({'model': state, '__author__': 'third_party', 'matching_heuristics': True}, stream)
target.with_suffix('.pkl.part').replace(target)
audit = {'source_url': URL, 'source_bytes': source.stat().st_size, 'source_sha256': sha(source),
         'converted_path': str(target), 'converted_sha256': sha(target),
         'conversion': "Same model/__author__/matching_heuristics wrapper as team converter"}
audit_path.write_text(json.dumps(audit, indent=2) + '\n')
print(json.dumps(audit, indent=2), flush=True)
