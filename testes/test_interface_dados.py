from interface.config import nome_modelo, material, ZONAS
from interface import dados_ui
from dominio.dados import BAIRROS


def test_nomes_modelos():
    assert nome_modelo('coleta_relu') == nome_modelo('relu')
    assert 'TensorFlow' in nome_modelo('cnn_tf')
    assert material('plastic')[0] == 'Plástico'
    assert material('Plástico')[0] == 'Plástico'
    assert set(ZONAS) == set(BAIRROS)
    assert len(set(ZONAS.values())) == len(BAIRROS)


def test_painel():
    base = dados_ui.painel()
    nova = {'texto':'Exemplo de relato fictício','bairro':'Centro','classe':0,'tema':'Limpeza urbana'}
    df = dados_ui.painel([nova])
    assert len(df) == len(base)+1
    assert df.iloc[-1].origem == 'Registro da sessão'


def test_selecao_validacao(monkeypatch):
    monkeypatch.setattr(dados_ui,'tem_pesos',lambda t:t!='rnn')
    dados={'lstm':{'historico':[{'val_accuracy':.8}],'metricas':{'accuracy':.99}},'transformer':{'historico':[{'val_accuracy':.9}],'metricas':{'accuracy':.5}},'rnn':{'historico':[{'val_accuracy':1.0}]}}
    assert dados_ui.automatico(['lstm','transformer','rnn'],dados)=='transformer'
    assert dados_ui.automatico(['rnn'],dados) is None


def test_pendencia_sem_metricas():
    d=dados_ui.tabela_resultados(['cnn_tf'],{})
    assert d.iloc[0]['Situação']=='Aguardando treino'
    assert d['Acurácia (%)'].isna().all()
