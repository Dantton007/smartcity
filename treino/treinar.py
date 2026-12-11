import argparse,time,json,os
from pathlib import Path
import numpy as np
from dominio.dados import RAIZ,TEMAS,tabulares,textos,dividir,divisao_imagens
from treino.comum import EXP,PESOS,salvar,sementes,torch_semente,treino_torch,prever_torch
from avaliacao.metricas import calcular,subgrupos


def fundamentos(epocas):
    from fundamentos.mlp_numpy import MLP
    from fundamentos.perceptron_numpy import Perceptron
    sementes(); x,y=tabulares(); tr,va,te=dividir(y)
    media=x[tr].mean(0); desvio=x[tr].std(0); x=(x-media)/desvio
    np.savez(PESOS/'coleta_escala.npz',media=media,desvio=desvio)
    p=Perceptron(4).ajustar(x[tr],y[tr]); np.savez(PESOS/'perceptron.npz',w=p.w,b=p.b)
    salvar('coleta_perceptron',{'epocas_solicitadas':epocas,'metricas':calcular(y[te],p.forward(x[te]),['Baixo','Alto'])})
    for nome in ['sigmoide','tanh','relu','leaky_relu']:
        m=MLP([4,16,12,8,1],nome); inicio=time.perf_counter()
        h=m.ajustar(x[tr],y[tr],x[va],y[va],epocas=max(60,epocas*10),taxa=.08)
        tempo=time.perf_counter()-inicio; m.salvar(PESOS/f'coleta_{nome}.npz')
        salvar(f'coleta_{nome}',{'historico':h,'epocas_solicitadas':epocas,'tempo_treino':tempo,'metricas':calcular(y[te],m.prever(x[te]),['Baixo','Alto'],m.forward(x[te]).ravel()),'parametros':sum(v.size for v in m.w+m.b)})
    xx=np.array([[0,0],[0,1],[1,0],[1,1]],float); yy=np.array([0,1,1,0]); pp=Perceptron(2).ajustar(xx,yy)
    mm=MLP([2,8,1],'tanh'); mm.ajustar(xx,yy,xx,yy,epocas=2500,taxa=.1,lote=4)
    salvar('xor',{'entradas':xx.tolist(),'esperado':yy.tolist(),'perceptron':pp.forward(xx).tolist(),'mlp':mm.prever(xx).tolist()})


def linguagem(epocas):
    import torch
    from modelos.pipeline_texto import vocabulario,codificar
    from modelos.texto import ModeloTexto
    from modelos.embeddings import pca2,agrupar
    from avaliacao.interpretacao import importancia_texto
    df=textos(); y=df.classe.to_numpy(); tr,va,te=dividir(y); df['divisao']='treino'; df.loc[va,'divisao']='validacao'; df.loc[te,'divisao']='teste'; df.to_csv(Path(os.environ.get('SMARTCITY_DADOS_GERADOS',RAIZ/'dados'))/'reclamacoes.csv',index=False)
    vocab=vocabulario(df.texto.iloc[tr]); x=torch.tensor(codificar(df.texto.tolist(),vocab)); y_t=torch.tensor(y)
    for tipo in ['rnn','lstm','transformer']:
        device=torch_semente(); m=ModeloTexto(len(vocab),len(TEMAS),tipo)
        h,t=treino_torch(m,x[tr],y_t[tr],x[va],y_t[va],epocas,device)
        p,inf=prever_torch(m,x[te],device); prev=p.argmax(1)
        torch.save({'estado':m.cpu().state_dict(),'vocab':vocab,'tipo':tipo,'classes':TEMAS},PESOS/f'{tipo}.pt')
        erros=[{'texto':df.texto.iloc[te[i]],'esperado':TEMAS[y[te[i]]],'previsto':TEMAS[prev[i]]} for i in np.flatnonzero(prev!=y[te])[:12]]
        salvar(tipo,{'historico':h,'epocas_solicitadas':epocas,'tempo_treino':t,'tempo_inferencia':inf,'n_teste':len(te),'parametros':sum(v.numel() for v in m.parameters()),'metricas':calcular(y[te],prev,TEMAS),'vies_bairro':subgrupos(y[te],prev,df.bairro.to_numpy()[te],TEMAS),'vies_estilo':subgrupos(y[te],prev,df.estilo.to_numpy()[te],TEMAS),'erros':erros})
        if tipo=='transformer':
            m.eval()
            with torch.no_grad(): emb=m.representar(x).numpy()
            df['grupo']=agrupar(emb); coords=pca2(emb); df['pca1']=coords[:,0]; df['pca2']=coords[:,1]; df.to_csv(EXP/'embeddings.csv',index=False)
            np.save(EXP/'embeddings.npy',emb)


def erros_imagem(p,y,te,classes,manifesto):
    prev=p.argmax(1)
    return [{'arquivo':manifesto['imagens'][int(te[i])]['arquivo'],'esperado':classes[int(y[te[i]])],'previsto':classes[int(prev[i])],'confianca':float(p[i,prev[i]])} for i in np.flatnonzero(prev!=y[te])[:12]]


def visao(epocas,pasta):
    from modelos.aumento import ampliar_treino
    import tensorflow as tf
    import torch
    from modelos.cnn_tf import construir
    from modelos.cnn_torch import CNN
    from avaliacao.interpretacao import gradcam
    sementes(); tf.keras.utils.set_random_seed(42); tf.config.experimental.enable_op_determinism()
    x,y,classes,tr,va,te,manifesto=divisao_imagens(pasta); x=x.astype('float32')/255
    xa,ya=ampliar_treino(x[tr],y[tr])
    (PESOS/'classes_imagem.json').write_text(json.dumps(classes,ensure_ascii=False))
    salvar('divisao_imagens',manifesto)
    for nome in ['mlp_imagem','cnn_sem_aumento','cnn_tf']:
        tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(42)
        m=construir(len(classes),mlp=nome=='mlp_imagem'); inicio=time.perf_counter()
        if nome=='cnn_tf':
            h=m.fit(xa,ya,validation_data=(x[va],y[va]),batch_size=32,epochs=epocas,verbose=2).history
        else: h=m.fit(x[tr],y[tr],validation_data=(x[va],y[va]),batch_size=32,epochs=epocas,verbose=2).history
        tempo=time.perf_counter()-inicio; inicio=time.perf_counter(); p=tf.nn.softmax(m.predict(x[te],verbose=0),axis=1).numpy(); inf=time.perf_counter()-inicio
        hist=[{'epoca':i+1,**{k:float(v[i]) for k,v in h.items()}} for i in range(epocas)]
        m.save(PESOS/f'{nome}.keras')
        salvar(nome,{'historico':hist,'tempo_treino':tempo,'tempo_inferencia':inf,'n_teste':len(te),'epocas_solicitadas':epocas,'assinatura_dados':manifesto['assinatura'],'parametros':m.count_params(),'tamanho_bytes':(PESOS/f'{nome}.keras').stat().st_size,'metricas':calcular(y[te],p.argmax(1),classes),'erros':erros_imagem(p,y,te,classes,manifesto)})
        if nome=='cnn_tf':
            erros=np.flatnonzero(p.argmax(1)!=y[te]); i=te[int(erros[0])] if len(erros) else te[0]; idx=int(np.flatnonzero(te==i)[0]); cam=gradcam(m,x[i]); filtros=m.get_layer('conv1').get_weights()[0]; mapas=tf.keras.Model(m.inputs,m.get_layer('conv1').output)(x[i:i+1]).numpy()[0]
            np.savez(EXP/'interpretacao_imagem.npz',imagem=x[i],cam=cam,filtros=filtros,mapas=mapas,esperado=classes[y[i]],previsto=classes[p[idx].argmax()])
    device=torch_semente(); m=CNN(len(classes)); xt=torch.from_numpy(x).permute(0,3,1,2); yt=torch.tensor(y)
    xat=torch.from_numpy(xa).permute(0,3,1,2); yat=torch.tensor(ya)
    h,t=treino_torch(m,xat,yat,xt[va],yt[va],epocas,device); p,inf=prever_torch(m,xt[te],device)
    torch.save(m.cpu().state_dict(),PESOS/'cnn_torch.pt')
    salvar('cnn_torch',{'historico':h,'tempo_treino':t,'tempo_inferencia':inf,'n_teste':len(te),'epocas_solicitadas':epocas,'assinatura_dados':manifesto['assinatura'],'parametros':sum(v.numel() for v in m.parameters()),'tamanho_bytes':(PESOS/'cnn_torch.pt').stat().st_size,'metricas':calcular(y[te],p.argmax(1),classes),'erros':erros_imagem(p,y,te,classes,manifesto)})


def transferencia(epocas,pasta):
    import torch
    import torch.nn.functional as F
    from modelos.finetuning import construir
    x,y,classes,tr,va,te,manifesto=divisao_imagens(pasta); salvar('divisao_transferencia',manifesto); xt=torch.from_numpy(x).permute(0,3,1,2).float()/255; xt=F.interpolate(xt,size=(128,128),mode='bilinear',align_corners=False)
    xt=(xt-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]; yt=torch.tensor(y)
    for estrategia in ['zero','congelado','parcial']:
        device=torch_semente(); m=construir(len(classes),estrategia); h,t=treino_torch(m,xt[tr],yt[tr],xt[va],yt[va],epocas,device,lr=.0003,lote=16); p,inf=prever_torch(m,xt[te],device)
        nome=f'resnet_{estrategia}'; torch.save({'estado':m.cpu().state_dict(),'classes':classes},PESOS/f'{nome}.pt')
        salvar(nome,{'historico':h,'tempo_treino':t,'tempo_inferencia':inf,'n_teste':len(te),'epocas_solicitadas':epocas,'assinatura_dados':manifesto['assinatura'],'parametros':sum(v.numel() for v in m.parameters()),'treinaveis':sum(v.numel() for v in m.parameters() if v.requires_grad),'tamanho_bytes':(PESOS/f'{nome}.pt').stat().st_size,'metricas':calcular(y[te],p.argmax(1),classes),'erros':erros_imagem(p,y,te,classes,manifesto)})


def main():
    p=argparse.ArgumentParser(); p.add_argument('etapa',choices=['fundamentos','texto','visao','transferencia','tudo']); p.add_argument('--epocas',type=int,default=10); p.add_argument('--imagens',default=None); a=p.parse_args()
    if a.epocas<1: p.error('Épocas deve ser positivo')
    for nome,f in [('fundamentos',lambda:fundamentos(a.epocas)),('texto',lambda:linguagem(a.epocas)),('visao',lambda:visao(a.epocas,a.imagens)),('transferencia',lambda:transferencia(a.epocas,a.imagens))]:
        if a.etapa in (nome,'tudo'): print('\nEtapa:',nome,flush=True); f()
    print('Resultados salvos em',EXP)

if __name__=='__main__': main()
