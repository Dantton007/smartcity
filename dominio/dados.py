from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from PIL import Image

RAIZ=Path(__file__).resolve().parents[1]
SEMENTE=42
BAIRROS=['Centro','Norte','Sul','Leste','Oeste']
TEMAS=['Limpeza urbana','Iluminação','Trânsito','Saúde','Obras']
FRASES=[['lixo acumulado na rua','coleta não passou','entulho na calçada','resíduo espalhado','lixeira transbordando','descarte irregular'],['poste apagado','lâmpada queimada','rua sem iluminação','luz pública piscando','poste sem luz','praça escura'],['semáforo quebrado','congestionamento na avenida','sinal de trânsito apagado','faixa de pedestres bloqueada','carros em fila','placa de trânsito danificada'],['posto de saúde sem atendimento','falta de médico','fila na unidade de saúde','vacina indisponível','consulta atrasada','remédio em falta'],['buraco no asfalto','calçada quebrada','obra abandonada','pavimento danificado','ponte precisando de reparo','cratera na via']]


def tabulares(n=1500):
    rng=np.random.default_rng(SEMENTE)
    x=np.column_stack([rng.integers(1000,30001,n),rng.integers(0,7,n),rng.integers(0,2,n),rng.integers(0,5,n)])
    z=x[:,0]/30000+.22*(x[:,1]>=4)+.45*x[:,2]+.08*x[:,3]+rng.normal(0,.08,n)
    return x.astype(float),(z>=.85).astype(int)


def textos(n_por_tema=180):
    rng=np.random.default_rng(SEMENTE); linhas=[]
    for classe,frases in enumerate(FRASES):
        for i in range(n_por_tema):
            bairro=str(rng.choice(BAIRROS)); estilo=str(rng.choice(['formal','informal'])); frase=str(rng.choice(frases))
            inicio=str(rng.choice(['Solicito providências:','Gostaria de informar:','Registro a ocorrência:'] if estilo=='formal' else ['oi,','gente,','ei,']))
            final=str(rng.choice(['desde ontem','há alguns dias','nesta semana','agora de manhã','perto da praça','na avenida principal']))
            linhas.append((f'{inicio} {frase} {final} no bairro {bairro}.',bairro,classe,estilo))
    return pd.DataFrame(linhas,columns=['texto','bairro','classe','estilo']).drop_duplicates().reset_index(drop=True)


def dividir(y):
    idx=np.arange(len(y)); tr,rest=train_test_split(idx,test_size=.30,stratify=y,random_state=42)
    va,te=train_test_split(rest,test_size=.5,stratify=np.asarray(y)[rest],random_state=42)
    return tr,va,te


CLASSES_IMAGEM=['cardboard','glass','metal','organic','paper','plastic','trash']


def imagens(pasta=None,tamanho=64,metadados=False):
    pasta=Path(pasta or RAIZ/'dados'/'imagens')
    classes=sorted(d.name for d in pasta.iterdir() if d.is_dir() and any(p.suffix.lower() in ('.jpg','.jpeg','.png','.webp') for p in d.rglob('*'))) if pasta.exists() else []
    if classes!=CLASSES_IMAGEM:
        raise ValueError(f'Base incompleta em {pasta}. Esperado: {CLASSES_IMAGEM}. Encontrado: {classes}. Execute dados/baixar_residuos.py.')
    xs=[];ys=[];nomes=[];hashes=set()
    for i,c in enumerate(classes):
        for p in sorted((pasta/c).rglob('*')):
            if p.suffix.lower() in ('.jpg','.jpeg','.png','.webp'):
                with Image.open(p) as im:
                    foto=np.asarray(im.convert('RGB').resize((tamanho,tamanho)),dtype=np.uint8)
                h=hashlib.sha256(foto.tobytes()).hexdigest()
                if h in hashes: continue
                hashes.add(h); xs.append(foto); ys.append(i); nomes.append({'arquivo':str(p.relative_to(pasta)),'classe':c,'sha256_pixels':h})
        if ys.count(i)<20: raise ValueError(f'Classe {c} precisa de pelo menos 20 imagens distintas.')
    saida=(np.stack(xs),np.asarray(ys),classes)
    return (*saida,nomes) if metadados else saida


def divisao_imagens(pasta=None):
    import json
    x,y,classes,nomes=imagens(pasta,metadados=True)
    tr,va,te=dividir(y)
    for rotulo,ids in [('treino',tr),('validacao',va),('teste',te)]:
        for i in ids: nomes[i]['divisao']=rotulo
    assinatura=hashlib.sha256(json.dumps(nomes,sort_keys=True).encode()).hexdigest()
    origem=Path(pasta or RAIZ/'dados'/'imagens')/'origem.json'
    manifesto={'classes':classes,'treino':len(tr),'validacao':len(va),'teste':len(te),'semente':42,'assinatura':assinatura,'imagens':nomes}
    if origem.exists():
        d=json.loads(origem.read_text()); manifesto['origem']={k:v for k,v in d.items() if k!='imagens'}
    return x,y,classes,tr,va,te,manifesto
