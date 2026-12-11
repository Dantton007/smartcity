import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from treino.comum import EXP


def main():
    pasta=EXP/'graficos'; pasta.mkdir(exist_ok=True); linhas=[]
    for f in sorted(EXP.glob('*.json')):
        d=json.loads(f.read_text());
        if not isinstance(d,dict): continue
        m=d.get('metricas')
        if not m: continue
        linhas.append({'modelo':f.stem,'acuracia':m['accuracy'],'f1_macro':m['f1_macro'],'tempo_treino':d.get('tempo_treino'),'tempo_inferencia':d.get('tempo_inferencia'),'parametros':d.get('parametros'),'tamanho_bytes':d.get('tamanho_bytes')})
        h=pd.DataFrame(d.get('historico',[]))
        if not h.empty:
            fig,axs=plt.subplots(1,2,figsize=(10,4))
            for ax,col in zip(axs,['loss','accuracy']): h.plot(x='epoca',y=[col,'val_'+col],ax=ax,title=col)
            fig.tight_layout(); fig.savefig(pasta/(f.stem+'_curvas.png'),dpi=130); plt.close(fig)
        labels=list(m['classes']); fig,ax=plt.subplots(); ax.imshow(m['matriz'],cmap='Blues'); ax.set_xticks(range(len(labels)),labels,rotation=45,ha='right'); ax.set_yticks(range(len(labels)),labels); ax.set(xlabel='Predito',ylabel='Real'); fig.tight_layout(); fig.savefig(pasta/(f.stem+'_matriz.png'),dpi=130); plt.close(fig)
    if linhas: pd.DataFrame(linhas).to_csv(EXP/'resultados.csv',index=False)

if __name__=='__main__': main()
