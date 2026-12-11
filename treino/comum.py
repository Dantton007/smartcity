import json,time,random,os
from pathlib import Path
import numpy as np
from dominio.dados import RAIZ

EXP=Path(os.environ.get('SMARTCITY_EXP',RAIZ/'experimentos')); PESOS=Path(os.environ.get('SMARTCITY_PESOS',RAIZ/'modelos_salvos'))
EXP.mkdir(exist_ok=True); PESOS.mkdir(exist_ok=True)


def salvar(nome,obj):
    (EXP/f'{nome}.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')


def sementes():
    random.seed(42); np.random.seed(42)


def torch_semente():
    import torch
    sementes(); torch.manual_seed(42)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def treino_torch(modelo,x,y,xv,yv,epocas,device,lr=.001,lote=32,aumento=None):
    import torch
    from torch.utils.data import DataLoader,TensorDataset
    modelo.to(device); opt=torch.optim.Adam(filter(lambda p:p.requires_grad,modelo.parameters()),lr=lr); loss=torch.nn.CrossEntropyLoss()
    loader=DataLoader(TensorDataset(x,y),batch_size=lote,shuffle=True,generator=torch.Generator().manual_seed(42))
    valid=DataLoader(TensorDataset(xv,yv),batch_size=lote)
    hist=[]; inicio=time.perf_counter()
    for ep in range(epocas):
        modelo.train()
        for m in modelo.modules():
            if isinstance(m,torch.nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()): m.eval()
        total=acertos=0
        for a,b in loader:
            a,b=a.to(device),b.to(device)
            if aumento is not None: a=aumento(a)
            opt.zero_grad(); out=modelo(a); erro=loss(out,b); erro.backward(); opt.step(); total+=erro.item()*len(b); acertos+=int((out.argmax(1)==b).sum())
        modelo.eval(); vl=va=0
        with torch.no_grad():
            for a,b in valid:
                a,b=a.to(device),b.to(device); out=modelo(a); vl+=loss(out,b).item()*len(b); va+=int((out.argmax(1)==b).sum())
        linha={'epoca':ep+1,'loss':total/len(y),'accuracy':acertos/len(y),'val_loss':vl/len(yv),'val_accuracy':va/len(yv)}; hist.append(linha); print(linha,flush=True)
    return hist,time.perf_counter()-inicio


def prever_torch(m,x,device):
    import torch
    m.eval(); inicio=time.perf_counter()
    with torch.no_grad(): p=torch.cat([m(a.to(device)).softmax(1).cpu() for a in x.split(64)]).numpy()
    return p,time.perf_counter()-inicio
