import numpy as np


def pca2(x):
    z=x-x.mean(0); _,_,v=np.linalg.svd(z,full_matrices=False)
    return z@v[:2].T


def agrupar(x,k=5):
    rng=np.random.default_rng(42); centros=x[rng.choice(len(x),k,replace=False)].copy()
    for _ in range(30):
        grupos=((x[:,None]-centros[None])**2).sum(2).argmin(1)
        for i in range(k):
            if np.any(grupos==i): centros[i]=x[grupos==i].mean(0)
    return grupos


def similares(x,q,n=5):
    score=(x@q)/(np.linalg.norm(x,axis=1)*np.linalg.norm(q)+1e-9)
    ids=np.argsort(-score)[:n]; return ids,score[ids]
