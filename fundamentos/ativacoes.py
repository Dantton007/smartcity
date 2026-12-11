import numpy as np


def ativar(z, nome):
    if nome == 'sigmoide':
        return 1 / (1 + np.exp(-np.clip(z, -60, 60)))
    if nome == 'tanh':
        return np.tanh(z)
    if nome == 'relu':
        return np.maximum(0, z)
    if nome == 'leaky_relu':
        return np.where(z > 0, z, .01*z)
    raise ValueError(nome)


def derivada(z, nome):
    if nome == 'sigmoide':
        a = ativar(z, nome)
        return a*(1-a)
    if nome == 'tanh':
        return 1-np.tanh(z)**2
    if nome == 'relu':
        return (z > 0).astype(float)
    if nome == 'leaky_relu':
        return np.where(z > 0, 1., .01)
    raise ValueError(nome)
