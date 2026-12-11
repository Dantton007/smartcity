import pytest


def test_torch():
    torch=pytest.importorskip('torch'); from modelos.cnn_torch import CNN
    m=CNN(6); assert tuple(m(torch.zeros(2,3,64,64)).shape)==(2,6)


def test_tensorflow():
    tf=pytest.importorskip('tensorflow'); from modelos.cnn_tf import construir
    m=construir(6); assert tuple(m(tf.zeros((2,64,64,3))).shape)==(2,6)
