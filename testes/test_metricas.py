from avaliacao.metricas import calcular


def test_classe_ausente():
    m=calcular([0,0],[0,0],['A','B']); assert m['classes']['B']['f1']==0; assert m['matriz']==[[2,0],[0,0]]
