import numpy as np
from dominio.dados import tabulares,dividir,textos


def test_divisao():
    x,y=tabulares(); a,b,c=dividir(y); assert not set(a)&set(b) and not set(a)&set(c) and not set(b)&set(c); assert len(a)+len(b)+len(c)==len(y)


def test_textos():
    df=textos(); assert not df.texto.duplicated().any(); assert set(df.classe)==set(range(5))
