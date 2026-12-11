import torch
from torch import nn


class ModeloTexto(nn.Module):
    def __init__(self,vocab,classes,tipo='lstm',dim=48,tamanho=32):
        super().__init__(); self.tipo=tipo
        self.emb=nn.Embedding(vocab,dim,padding_idx=0)
        if tipo=='transformer':
            self.pos=nn.Embedding(tamanho,dim)
            self.att=nn.MultiheadAttention(dim,4,batch_first=True)
            self.norm=nn.LayerNorm(dim)
            self.ff=nn.Sequential(nn.Linear(dim,96),nn.ReLU(),nn.Linear(96,dim))
            self.norm2=nn.LayerNorm(dim)
        elif tipo=='lstm': self.rec=nn.LSTM(dim,dim,batch_first=True)
        else: self.rec=nn.RNN(dim,dim,batch_first=True)
        self.saida=nn.Linear(dim,classes)

    def representar(self,x):
        mask=x.ne(0); z=self.emb(x)
        if self.tipo=='transformer':
            z=z+self.pos(torch.arange(x.shape[1],device=x.device))[None]
            a,self.atencao=self.att(z,z,z,key_padding_mask=~mask,need_weights=True)
            z=self.norm(z+a); z=self.norm2(z+self.ff(z))
            return (z*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
        z,_=self.rec(z)
        return z[torch.arange(len(x),device=x.device),mask.sum(1).clamp(min=1)-1]

    def forward(self,x): return self.saida(self.representar(x))
