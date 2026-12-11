import io
import zipfile
import numpy as np
import pytest
from PIL import Image
from dominio.urgencia import detectar, avaliar_exemplos
from modelos.aumento import ampliar_treino
from dominio.dados import divisao_imagens, CLASSES_IMAGEM
from treino.verificar import comparar


def test_urgencia():
    assert detectar('Fios elétricos caídos na avenida')['possivel_urgencia']
    assert not detectar('O lixo está acumulado')['possivel_urgencia']
    assert not detectar('')['possivel_urgencia']
    assert len(avaliar_exemplos()['exemplos'])==10


def test_atencao_real():
    pytest.importorskip('torch')
    from dominio.inferencia import atencao
    palavras,a=atencao('poste sem luz na rua')
    assert a.shape==(len(palavras),len(palavras))
    assert np.isfinite(a).all()
    assert np.allclose(a.sum(axis=1),1,atol=1e-5)


def test_aumento_deterministico():
    x=np.ones((2,64,64,3),dtype=np.float32)*.5; y=np.array([0,1])
    a,b=ampliar_treino(x,y); c,d=ampliar_treino(x,y)
    assert a.shape==(4,64,64,3)
    assert np.array_equal(a,c) and np.array_equal(b,d)
    assert np.array_equal(a[:2],x) and not np.array_equal(a[2:],x)
    assert b.tolist()==[0,1,0,1] and a.min()>=0 and a.max()<=1


def test_realwaste_preparacao(tmp_path):
    from dados.baixar_residuos import preparar
    rng=np.random.default_rng(42); arq=tmp_path/'realwaste.zip'
    origens=['Cardboard','Glass','Metal','Food Organics','Paper','Plastic','Miscellaneous Trash','Vegetation','Textile Trash']
    with zipfile.ZipFile(arq,'w') as z:
        for classe in origens:
            for i in range(20):
                b=io.BytesIO(); Image.fromarray(rng.integers(0,256,(20,20,3),dtype=np.uint8)).save(b,format='PNG'); z.writestr(f'RealWaste/{classe}/{i}.png',b.getvalue())
    pasta=tmp_path/'imagens'; cont=preparar(arq,pasta,20); assert set(cont)==set(CLASSES_IMAGEM)
    x,y,classes,tr,va,te,m=divisao_imagens(pasta)
    assert len(y)==140 and len(set(tr)&set(te))==0 and set(classes)==set(CLASSES_IMAGEM)
    assert m['assinatura']==divisao_imagens(pasta)[-1]['assinatura']
    with pytest.raises(FileExistsError): preparar(arq,pasta,20)


def test_reproducao_compara_assinaturas():
    a={'m':{'assinatura_dados':'a','metricas':{'accuracy':.8,'f1_macro':.7}}}
    b={'m':{'assinatura_dados':'a','metricas':{'accuracy':.81,'f1_macro':.72}}}
    r=comparar(a,b); assert r[0]['dentro_tolerancia'] and not r[1]['dentro_tolerancia']
    b['m']['assinatura_dados']='b'
    with pytest.raises(ValueError): comparar(a,b)
