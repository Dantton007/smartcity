from modelos.pipeline_texto import tokens,vocabulario,codificar


def test_tokens():
    assert tokens('  LÂMPADA, queimada!')==['lâmpada','queimada']


def test_vazio_desconhecido():
    v=vocabulario(['lixo']); assert codificar(['','novo'],v,3).tolist()==[[1,0,0],[1,0,0]]
