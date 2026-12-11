import numpy as np
import pytest
from fundamentos.mlp_numpy import MLP
from fundamentos.perceptron_numpy import Perceptron


def test_gradiente_numerico():
    m=MLP([2,3,1],'tanh'); x=np.array([[.2,.5],[.7,.4]]); y=np.array([0,1]); gw,gb=m.gradientes(x,y); eps=1e-5
    for pesos,grads in [(m.w,gw),(m.b,gb)]:
        for w,g in zip(pesos,grads):
            for idx in np.ndindex(w.shape):
                antigo=w[idx]; w[idx]=antigo+eps; a=m.perda(x,y); w[idx]=antigo-eps; b=m.perda(x,y); w[idx]=antigo
                assert abs((a-b)/(2*eps)-g[idx])<1e-6


def test_dimensao():
    with pytest.raises(ValueError): MLP([2,3,1]).forward([[1,2,3]])
    with pytest.raises(ValueError): Perceptron(2).forward([1,2,3])


def test_xor():
    x=np.array([[0,0],[0,1],[1,0],[1,1]],float); y=np.array([0,1,1,0]); p=Perceptron(2).ajustar(x,y); assert not np.array_equal(p.forward(x),y)
    m=MLP([2,8,1],'tanh'); m.ajustar(x,y,x,y,epocas=2500,taxa=.1,lote=4); assert np.array_equal(m.prever(x),y)
