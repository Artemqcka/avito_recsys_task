"""Sharded embedding persistence avoids a full CPU copy of multi-GB tables."""
import json
from pathlib import Path
import torch
from validation.io import file_hash,write_json
from .models import MessageRetriever


def save(model,out,metadata):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    dense={k:v.detach().cpu() for k,v in model.state_dict().items() if k!='item.id.weight'}
    torch.save(dense,out/'dense.pt')
    shards=[];step=131072
    for start in range(0,len(model.item.id.weight),step):
        path=out/f'embedding_{start//step:04d}.pt'
        temporary=path.with_suffix('.building.pt')
        torch.save(model.item.id.weight[start:start+step].detach().cpu().clone(),temporary);temporary.replace(path)
        shards.append({'start':start,'rows':min(step,len(model.item.id.weight)-start),'path':path.name,'sha256':file_hash(path)})
    metadata=dict(metadata,embedding_shards=shards,dense_sha256=file_hash(out/'dense.pt'))
    write_json(out/'checkpoint.json',metadata)
    return metadata


def load(out,device='cuda',verify=False):
    out=Path(out);m=json.loads((out/'checkpoint.json').read_text())
    model=MessageRetriever(m['catalog']['vocabulary_size'],m['catalog']['metadata_sizes'],m['config'],m['encoder'],device=device).to(device)
    if verify and file_hash(out/'dense.pt')!=m['dense_sha256']:raise ValueError('Dense checkpoint hash mismatch')
    state=torch.load(out/'dense.pt',map_location=device,weights_only=True)
    missing=model.load_state_dict(state,strict=False).missing_keys
    if missing!=['item.id.weight']:raise ValueError('Checkpoint schema mismatch')
    with torch.no_grad():
        for shard in m['embedding_shards']:
            path=out/shard['path']
            if verify and file_hash(path)!=shard['sha256']:raise ValueError('Embedding checkpoint hash mismatch')
            values=torch.load(path,map_location='cpu',weights_only=True)
            model.item.id.weight[shard['start']:shard['start']+shard['rows']].copy_(values)
    return model,m
