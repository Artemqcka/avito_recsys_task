"""Interchangeable message-query encoders, one item tower and contrastive loss."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ItemTower(nn.Module):
    def __init__(self,vocabulary,metadata_sizes,c,device=None):
        super().__init__();self.c=c;d=c['dimension']
        self.id=nn.Embedding(vocabulary,c['item_id_dimension'],padding_idx=0,sparse=True,device=device)
        nn.init.normal_(self.id.weight,std=.02)
        with torch.no_grad():self.id.weight[0].zero_()
        self.meta=nn.ModuleList([nn.Embedding(n,16,padding_idx=0) for n in metadata_sizes])
        self.id_projection=nn.Linear(c['item_id_dimension'],d,bias=False)
        self.metadata_projection=nn.Sequential(nn.Linear(48+6,d),nn.GELU(),nn.Linear(d,d))
        self.register_buffer('catalog_metadata',torch.zeros((vocabulary,3),dtype=torch.int32,device=device),persistent=False)
        self.register_buffer('known',torch.zeros(vocabulary,dtype=torch.bool,device=device),persistent=False)

    def bind(self,metadata,known):
        self.catalog_metadata=metadata;self.known=known

    def forward(self,rows,statistics,override=None):
        codes=torch.where((rows<3)|self.known[rows],rows,torch.ones_like(rows))
        if self.training and self.c['id_dropout']:
            drop=(torch.rand(rows.shape,device=rows.device)<self.c['id_dropout'])&(codes>=3)
            codes=torch.where(drop,torch.ones_like(codes),codes)
        metadata=self.catalog_metadata[rows].long()
        if override is not None:metadata=torch.where((rows==1).unsqueeze(-1),override,metadata)
        parts=[emb(metadata[...,i]) for i,emb in enumerate(self.meta)]
        values=torch.cat(parts+[statistics[rows].float()],dim=-1)
        vector=self.id_projection(self.id(codes))+self.metadata_projection(values)
        vector=F.normalize(vector.float(),dim=-1)
        return vector*(rows!=0).unsqueeze(-1)


class MessageRetriever(nn.Module):
    def __init__(self,vocabulary,metadata_sizes,c,encoder='pooling',device=None):
        super().__init__();self.c=c;self.encoder_name=encoder;d=c['dimension'];length=c['sequence_length']
        self.item=ItemTower(vocabulary,metadata_sizes,c,device)
        self.event=nn.Embedding(4,d,padding_idx=0);self.age=nn.Embedding(64,d,padding_idx=0)
        self.position=nn.Embedding(length+1,d);self.anchor_flag=nn.Embedding(2,d)
        self.context_flag=nn.Embedding(2,d);self.query_token=nn.Parameter(torch.randn(d)*.02)
        self.norm=nn.LayerNorm(d)
        self.output=nn.Sequential(nn.Linear(3*d if encoder=='pooling' else d,2*d),nn.GELU(),nn.Dropout(c['dropout']),nn.Linear(2*d,d))
        if encoder!='pooling':
            layer=nn.TransformerEncoderLayer(d,c['attention_heads'],4*d,c['dropout'],activation='gelu',batch_first=True,norm_first=True)
            self.transformer=nn.TransformerEncoder(layer,c['transformer_layers'],enable_nested_tensor=False)
        else:self.transformer=None

    def encode(self,batch,statistics,return_hidden=False):
        rows=batch['items'];b,l=rows.shape
        override=torch.stack([batch['query_context'][:,0,None].expand(-1,l),
          batch['query_context'][:,1,None].expand(-1,l),batch['location']],dim=-1).long()
        item=self.item(rows,statistics,override)
        h=item+self.event(batch['types'])+self.age(batch['age'])+self.position(torch.arange(l,device=rows.device))[None]
        h=h+self.anchor_flag(batch['anchor'])+self.context_flag(batch['context'])
        valid=rows>0;h=self.norm(h)*valid.unsqueeze(-1)
        anchor=self.item(batch['anchor_rows'],statistics)
        context=F.normalize(torch.cat([self.item.meta[i](batch['query_context'][:,i]) for i in range(3)],dim=-1).float(),dim=-1)
        # Reuse the item metadata projection, with fixed zero statistics.
        context=self.item.metadata_projection(torch.cat([context,torch.zeros((b,6),device=rows.device)],dim=-1)).float()
        if self.encoder_name=='pooling':
            weights=batch['recency']*torch.where(batch['types']==2,3.,torch.where(batch['types']==3,3.,1.))*valid
            pooled=(h*weights.unsqueeze(-1)).sum(1)/weights.sum(1,keepdim=True).clamp_min(1e-8)
            query=self.output(torch.cat([pooled,anchor,context],dim=-1));hidden=h
        else:
            token=self.norm(anchor+context+self.query_token)[...,None,:]
            h=torch.cat([h,token],dim=1)
            padding=torch.cat([~valid,torch.zeros((b,1),dtype=torch.bool,device=rows.device)],dim=1)
            mask=torch.triu(torch.ones((l+1,l+1),dtype=torch.bool,device=rows.device),diagonal=1) if self.encoder_name=='causal' else None
            hidden=self.transformer(h,mask=mask,src_key_padding_mask=padding)
            query=self.output(hidden[:,-1]);hidden=hidden[:,:l]
        query=F.normalize(query.float(),dim=-1)
        return (query,hidden) if return_hidden else query


def unique_mask(ids):
    eq=ids[:,:,None]==ids[:,None,:]
    previous=torch.tril(torch.ones(ids.shape[1:]*2,device=ids.device,dtype=torch.bool),diagonal=-1)
    # eq[row,current,previous] is true for an earlier copy.
    return (ids>0)&~(eq&previous).any(-1)


def contrastive_loss(query,positives,negatives,model,statistics,temperature):
    pos_mask=unique_mask(positives);neg_mask=unique_mask(negatives)
    neg_mask &= ~(negatives[:,:,None]==positives[:,None,:]).any(-1)
    ids=torch.cat([positives,negatives],dim=1)
    vectors=model.item(ids,statistics)
    # Float32 loss reduction, including under mixed-precision encoding.
    logits=(query[:,None,:].float()*vectors.float()).sum(-1)/temperature
    mask=torch.cat([pos_mask,neg_mask],dim=1)
    denominator=torch.logsumexp(logits.masked_fill(~mask,-1e9),dim=1)
    p=positives.shape[1]
    positive_mean=(logits[:,:p]*pos_mask).sum(1)/pos_mask.sum(1).clamp_min(1)
    usable=pos_mask.any(1)&neg_mask.any(1)
    if not usable.any():return logits.sum()*0
    return (denominator-positive_mean)[usable].mean()


def mask_history(batch,rate):
    """Mask identity AND item metadata/statistics; never mask the anchor ID."""
    rows=batch['items'];valid=(rows>=3)&(rows!=batch['anchor_rows'][:,None])
    chosen=(torch.rand(rows.shape,device=rows.device)<rate)&valid
    # At most one auxiliary reconstruction target per query keeps cost bounded.
    random=torch.rand(rows.shape,device=rows.device).masked_fill(~valid,-1)
    target_position=random.argmax(1);has_target=valid.any(1)
    target=rows.gather(1,target_position[:,None]).squeeze(1)
    target=torch.where(has_target,target,torch.zeros_like(target))
    chosen |= (rows==target[:,None])&has_target[:,None]
    result=dict(batch);result['items']=rows.masked_fill(chosen,2)
    for name in ['location','anchor','context']:
        result[name]=batch[name].masked_fill(chosen,2 if name=='location' else 0)
    return result,target,target_position,chosen
