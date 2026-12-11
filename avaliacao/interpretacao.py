import numpy as np


def gradcam(modelo,imagem):
    import tensorflow as tf
    rede=tf.keras.Model(modelo.inputs,[modelo.get_layer('conv2').output,modelo.output])
    with tf.GradientTape() as tape:
        mapas,logits=rede(imagem[None]); classe=tf.argmax(logits[0]); alvo=logits[0,classe]
    grad=tape.gradient(alvo,mapas)
    cam=tf.nn.relu(tf.reduce_sum(mapas[0]*tf.reduce_mean(grad,axis=(0,1,2)),axis=-1)).numpy()
    return cam/(cam.max()+1e-9)


def importancia_texto(modelo,ids):
    import torch
    with torch.no_grad():
        base=modelo(ids).softmax(1)[0]; classe=int(base.argmax()); saida=[]
        for i in range(ids.shape[1]):
            if int(ids[0,i])==0: break
            copia=ids.clone(); copia[0,i]=1
            saida.append(float(base[classe]-modelo(copia).softmax(1)[0,classe]))
    return saida


def atencao_texto(modelo, ids):
    import torch
    if modelo.tipo != 'transformer':
        raise ValueError('A atenção está disponível apenas para o Transformer.')
    modelo.eval()
    with torch.no_grad():
        modelo(ids)
        n=int(ids[0].ne(0).sum())
        # Atenção média entre cabeças; remove padding de consultas e chaves.
        return modelo.atencao[0,:n,:n].detach().cpu().numpy().copy()
