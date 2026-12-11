import json
import numpy as np
from PIL import Image
from treino.comum import PESOS
from fundamentos.mlp_numpy import MLP
from dominio.dados import TEMAS,BAIRROS

ORIENTACOES={'paper':'Coleta seletiva de papel limpo e seco.','cardboard':'Coleta seletiva de papelão limpo e seco.','plastic':'Coleta seletiva de plástico.','glass':'Coleta seletiva de vidro; proteja cacos.','metal':'Coleta seletiva de metal.','trash':'Verifique a possibilidade de reciclagem; rejeitos vão à coleta comum.','organic':'Compostagem ou coleta de orgânicos quando disponível.'}


def coleta(pop,dia,eventos,bairro,modelo):
    with np.load(PESOS/'coleta_escala.npz') as d: x=(np.array([[pop,dia,int(eventos),BAIRROS.index(bairro)]])-d['media'])/d['desvio']
    if modelo=='perceptron':
        with np.load(PESOS/'perceptron.npz') as d: return int((x@d['w']+d['b'])[0]>=0),None
    m=MLP.carregar(PESOS/f'coleta_{modelo}.npz'); p=float(m.forward(x)[0,0]); return int(p>=.5),p


def carregar_texto(tipo):
    import torch
    from modelos.texto import ModeloTexto
    d=torch.load(PESOS/f'{tipo}.pt',map_location='cpu',weights_only=True); m=ModeloTexto(len(d['vocab']),len(d['classes']),d['tipo']); m.load_state_dict(d['estado']); m.eval(); return m,d['vocab']


def texto(frase,tipo):
    import torch
    from modelos.pipeline_texto import codificar,tokens
    from avaliacao.interpretacao import importancia_texto
    m,v=carregar_texto(tipo); ids=torch.tensor(codificar([frase],v))
    with torch.no_grad(): p=m(ids).softmax(1)[0].numpy()
    return TEMAS,p,list(zip(tokens(frase)[:32],importancia_texto(m,ids)))


def atencao(frase):
    import torch
    from modelos.pipeline_texto import codificar,tokens
    from avaliacao.interpretacao import atencao_texto
    m,v=carregar_texto('transformer'); ids=torch.tensor(codificar([frase],v))
    palavras=tokens(frase)[:32] or ['<desconhecido>']
    return palavras,atencao_texto(m,ids)


def imagem(arquivo,tipo):
    import numpy as np
    im=np.asarray(Image.open(arquivo).convert('RGB').resize((64,64)),dtype=np.float32)/255
    if tipo=='cnn_tf':
        import tensorflow as tf
        from avaliacao.interpretacao import gradcam
        m=tf.keras.models.load_model(PESOS/'cnn_tf.keras',compile=False); p=tf.nn.softmax(m(im[None]),axis=1).numpy()[0]; cam=gradcam(m,im)
        classes=json.loads((PESOS/'classes_imagem.json').read_text())
    else:
        import torch
        x=torch.tensor(im).permute(2,0,1)[None]; cam=None
        if tipo=='cnn_torch':
            from modelos.cnn_torch import CNN
            classes=json.loads((PESOS/'classes_imagem.json').read_text()); m=CNN(len(classes)); m.load_state_dict(torch.load(PESOS/'cnn_torch.pt',map_location='cpu',weights_only=True))
        else:
            from modelos.finetuning import construir
            d=torch.load(PESOS/f'{tipo}.pt',map_location='cpu',weights_only=True); classes=d['classes']; m=construir(len(classes),'zero',False); m.load_state_dict(d['estado']); x=torch.nn.functional.interpolate(x,size=(128,128),mode='bilinear',align_corners=False); x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        m.eval()
        with torch.no_grad(): p=m(x).softmax(1).numpy()[0]
    return im,classes,p,cam
