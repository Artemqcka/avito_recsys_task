"""Compact shared sequence arrays; labels never enter query encoders."""
from pathlib import Path
import numpy as np
import torch


class SequenceData:
    def __init__(self,manifest,training=False):
        self.manifest=manifest;self.sequence=manifest['sequence'] if 'sequence' in manifest else manifest
        root=Path(self.sequence['root'])
        self.arrays={name:np.load(root/f'{name}.npy',mmap_mode='r') for name in
          ['items','types','age','recency','anchor','location','context','anchor_rows','query_context']}
        if training:
            self.arrays.update({name:np.load(Path(manifest['root'])/f'{name}.npy',mmap_mode='r') for name in ['positives','negatives']})
        self.size=len(self.arrays['items'])

    def batch(self,indices,device='cuda'):
        return {name:torch.as_tensor(np.array(values[indices],copy=True),device=device,
          dtype=torch.float32 if name=='recency' else torch.long) for name,values in self.arrays.items()}
