import re
import unicodedata
from collections import Counter
import numpy as np


def tokens(texto):
    return re.findall(r'\w+',unicodedata.normalize('NFKC',str(texto)).casefold())


def vocabulario(textos,limite=3000):
    c=Counter(t for x in textos for t in tokens(x))
    return {'<pad>':0,'<unk>':1,**{t:i+2 for i,(t,_) in enumerate(c.most_common(limite-2))}}


def codificar(textos,vocab,tamanho=32):
    x=np.zeros((len(textos),tamanho),dtype=np.int64)
    for i,frase in enumerate(textos):
        ids=[vocab.get(t,1) for t in tokens(frase)][:tamanho] or [1]
        x[i,:len(ids)]=ids
    return x
