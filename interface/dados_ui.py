import json
import numpy as np
import pandas as pd
from dominio.dados import RAIZ, TEMAS
from treino.comum import EXP, PESOS
from interface.config import nome_modelo


def registros():
    dados = {}
    for caminho in sorted(EXP.glob('*.json')):
        try:
            item = json.loads(caminho.read_text(encoding='utf8'))
            if isinstance(item, dict):
                dados[caminho.stem] = item
            elif isinstance(item,list) and caminho.stem.startswith('reproducao_'):
                dados[caminho.stem] = {'comparacoes':item}
        except (OSError, ValueError):
            continue
    return dados


def tem_pesos(tipo):
    if tipo == 'perceptron':
        return (PESOS/'perceptron.npz').is_file() and (PESOS/'coleta_escala.npz').is_file()
    if tipo in ('relu','sigmoide','tanh','leaky_relu'):
        return (PESOS/f'coleta_{tipo}.npz').is_file() and (PESOS/'coleta_escala.npz').is_file()
    if tipo in ('cnn_tf','cnn_torch'):
        ext = 'keras' if tipo == 'cnn_tf' else 'pt'
        return (PESOS/f'{tipo}.{ext}').is_file() and (PESOS/'classes_imagem.json').is_file()
    return (PESOS/f'{tipo}.pt').is_file()


def automatico(tipos, resultados=None):
    resultados = registros() if resultados is None else resultados
    disponiveis = [t for t in tipos if tem_pesos(t)]
    if not disponiveis:
        return None
    def nota(t):
        h = resultados.get(t, resultados.get('coleta_'+t, {})).get('historico', [])
        return h[-1].get('val_accuracy', -1) if h else -1
    # A escolha usa validação, nunca os resultados do teste.
    return max(disponiveis, key=nota)


def painel(novas=()):
    arquivo = RAIZ/'dados'/'reclamacoes.csv'
    df = pd.read_csv(arquivo) if arquivo.exists() else pd.DataFrame(columns=['texto','bairro','classe'])
    df['tema'] = df.classe.map(dict(enumerate(TEMAS)))
    df['origem'] = 'Base demonstrativa'
    if novas:
        n = pd.DataFrame(novas).assign(origem='Registro da sessão')
        df = pd.concat([df,n], ignore_index=True)
    return df


def tabela_resultados(chaves, dados):
    linhas = []
    for k in chaves:
        r = dados.get(k, {})
        m = r.get('metricas', {})
        linhas.append({'Modelo': nome_modelo(k), 'Situação': 'Executado' if m else 'Aguardando treino',
                       'Acurácia (%)': 100*m['accuracy'] if 'accuracy' in m else np.nan,
                       'F1 macro (%)': 100*m['f1_macro'] if 'f1_macro' in m else np.nan,
                       'Treino (s)': r.get('tempo_treino'), 'Inferência (s)': r.get('tempo_inferencia'),
                       'Parâmetros': r.get('parametros'), 'Tamanho (MB)': r['tamanho_bytes']/1e6 if 'tamanho_bytes' in r else np.nan})
    return pd.DataFrame(linhas)
