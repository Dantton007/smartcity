import numpy as np
from fundamentos.ativacoes import ativar, derivada


class MLP:
    def __init__(self, camadas, ativacao='relu', semente=42):
        rng = np.random.default_rng(semente)
        self.ativacao = ativacao
        self.w = [rng.normal(0, np.sqrt(2/a if ativacao in ('relu','leaky_relu') else 1/a), (a,b)) for a,b in zip(camadas[:-1],camadas[1:])]
        self.b = [np.zeros((1,b)) for b in camadas[1:]]

    def forward(self, x):
        a = np.atleast_2d(np.asarray(x,dtype=float))
        if a.shape[1] != self.w[0].shape[0] or not len(a):
            raise ValueError('Entrada vazia ou dimensão incorreta')
        self.a, self.z = [a], []
        for i,(w,b) in enumerate(zip(self.w,self.b)):
            z = a@w+b
            a = ativar(z, 'sigmoide' if i==len(self.w)-1 else self.ativacao)
            self.z.append(z); self.a.append(a)
        return a

    def perda(self,x,y):
        p = np.clip(self.forward(x),1e-9,1-1e-9)
        y = np.asarray(y).reshape(p.shape)
        return float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))

    def gradientes(self,x,y):
        p = self.forward(x)
        delta = (p-np.asarray(y).reshape(p.shape))/len(p)
        gw,gb = [],[]
        for i in range(len(self.w)-1,-1,-1):
            gw.insert(0,self.a[i].T@delta)
            gb.insert(0,delta.sum(axis=0,keepdims=True))
            if i:
                delta = (delta@self.w[i].T)*derivada(self.z[i-1],self.ativacao)
        return gw,gb

    def prever(self,x):
        return (self.forward(x).ravel()>=.5).astype(int)

    def ajustar(self,x,y,xv,yv,epocas=150,taxa=.05,lote=32):
        rng=np.random.default_rng(42); historico=[]
        for ep in range(epocas):
            ordem=rng.permutation(len(x)); normas=[]
            for ids in np.array_split(ordem, max(1,int(np.ceil(len(x)/lote)))):
                gw,gb=self.gradientes(x[ids],y[ids]); normas.append([np.linalg.norm(g) for g in gw])
                for i in range(len(self.w)):
                    self.w[i]-=taxa*gw[i]; self.b[i]-=taxa*gb[i]
            historico.append({'epoca':ep+1,'loss':self.perda(x,y),'val_loss':self.perda(xv,yv),'accuracy':float(np.mean(self.prever(x)==y)),'val_accuracy':float(np.mean(self.prever(xv)==yv)),'gradientes':np.mean(normas,axis=0).tolist()})
        return historico

    def salvar(self,path):
        np.savez(path,ativacao=self.ativacao,**{f'w{i}':v for i,v in enumerate(self.w)},**{f'b{i}':v for i,v in enumerate(self.b)})

    @classmethod
    def carregar(cls,path):
        with np.load(path,allow_pickle=False) as d:
            w=[d[f'w{i}'] for i in range(sum(k.startswith('w') for k in d.files))]
            obj=cls([w[0].shape[0]]+[v.shape[1] for v in w],str(d['ativacao']))
            obj.w=w; obj.b=[d[f'b{i}'] for i in range(len(w))]
        return obj
