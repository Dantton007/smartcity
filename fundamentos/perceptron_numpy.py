import numpy as np


class Perceptron:
    def __init__(self, entradas, taxa=.05):
        self.w = np.zeros(entradas)
        self.b = 0.
        self.taxa = taxa

    def forward(self, x):
        x = np.asarray(x)
        if x.shape[-1] != len(self.w):
            raise ValueError('Dimensão incorreta')
        return (x @ self.w + self.b >= 0).astype(int)

    def ajustar(self, x, y, epocas=50):
        for _ in range(epocas):
            for entrada, alvo in zip(x, y):
                erro = alvo - self.forward(entrada)
                self.w += self.taxa * erro * entrada
                self.b += self.taxa * erro
        return self
