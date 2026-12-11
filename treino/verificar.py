import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from treino.comum import EXP

GRUPOS={'fundamentos':['coleta_perceptron','coleta_sigmoide','coleta_tanh','coleta_relu','coleta_leaky_relu'],'texto':['rnn','lstm','transformer'],'visao':['mlp_imagem','cnn_sem_aumento','cnn_tf','cnn_torch'],'transferencia':['resnet_zero','resnet_congelado','resnet_parcial']}


def comparar(antes,atual):
    linhas=[]
    for nome,old in antes.items():
        new=atual[nome]
        if old.get('assinatura_dados')!=new.get('assinatura_dados'):
            raise ValueError(f'{nome}: dados diferentes entre execuções.')
        for met in ['accuracy','f1_macro']:
            a,b=old['metricas'][met],new['metricas'][met]; dif=abs(a-b)
            linhas.append({'modelo':nome,'metrica':met,'antes':a,'atual':b,'diferenca':dif,'dentro_tolerancia':dif<=.01+1e-9})
    return linhas


def main():
    p=argparse.ArgumentParser(); p.add_argument('etapa',choices=GRUPOS); p.add_argument('--epocas',type=int,default=10); p.add_argument('--imagens'); a=p.parse_args()
    nomes=GRUPOS[a.etapa]; faltam=[n for n in nomes if not (EXP/f'{n}.json').exists()]
    if faltam: p.error('Execute o treino original antes: '+', '.join(faltam))
    antes={n:json.loads((EXP/f'{n}.json').read_text()) for n in nomes}
    for n,d in antes.items():
        if d.get('epocas_solicitadas',10)!=a.epocas: p.error(f'Use o mesmo número de épocas do treino original ({n}).')
    cmd=[sys.executable,'-m','treino.treinar',a.etapa,'--epocas',str(a.epocas)]
    if a.imagens: cmd+=['--imagens',a.imagens]
    with tempfile.TemporaryDirectory() as temp:
        caminho=Path(temp); env={**os.environ,'SMARTCITY_EXP':str(caminho/'exp'),'SMARTCITY_PESOS':str(caminho/'pesos'),'SMARTCITY_DADOS_GERADOS':str(caminho)}
        subprocess.run(cmd,check=True,env=env)
        atual={n:json.loads((caminho/'exp'/f'{n}.json').read_text()) for n in nomes}
        linhas=comparar(antes,atual)
    r={'etapa':a.etapa,'epocas':a.epocas,'tolerancia':.01,'comparacoes':linhas,'aprovado':all(l['dentro_tolerancia'] for l in linhas)}
    (EXP/f'reproducao_{a.etapa}.json').write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2)); sys.exit(0 if r['aprovado'] else 1)


if __name__=='__main__': main()
