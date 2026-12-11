import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import altair as alt
import streamlit as st
from dominio.dados import RAIZ
from treino.comum import EXP
from interface.config import nome_modelo, material, VERDE, AZUL
from interface.dados_ui import registros, tabela_resultados
from interface.visual import cabecalho, grafico, barras

GRUPOS = {
    'Fundamentos neurais': ['coleta_perceptron','coleta_sigmoide','coleta_tanh','coleta_relu','coleta_leaky_relu'],
    'Funções de ativação': ['coleta_sigmoide','coleta_tanh','coleta_relu','coleta_leaky_relu'],
    'Visão computacional': ['mlp_imagem','cnn_sem_aumento','cnn_tf'],
    'Linguagem natural': ['rnn','lstm','transformer'],
    'Transferência de aprendizado': ['resnet_zero','resnet_congelado','resnet_parcial'],
    'Comparação de frameworks': ['cnn_tf','cnn_torch'],
}
DESCRICOES = {
    'Fundamentos neurais':'Perceptron e MLP em NumPy; propagação, gradiente e demonstração do XOR.',
    'Funções de ativação':'Compare a convergência e a norma dos gradientes em diferentes funções.',
    'Visão computacional':'Compare a MLP de imagens, a CNN própria e o aumento de dados.',
    'Linguagem natural':'Compare redes recorrentes, memória e atenção no encaminhamento de relatos.',
    'Transferência de aprendizado':'Compare inicialização aleatória, extração de características e ajuste parcial.',
    'Comparação de frameworks':'Compare a CNN em TensorFlow e PyTorch: métricas, tempo e parâmetros.',
}
COLS = {'loss':'Perda de treino','val_loss':'Perda de validação','accuracy':'Acurácia de treino','val_accuracy':'Acurácia de validação'}


def curvas(r):
    h=pd.DataFrame(r.get('historico',[]))
    if h.empty:
        st.caption('Curvas por época não registradas para este modelo.'); return
    a,b=st.columns(2)
    for c, titulo, cols in [(a,'Curvas de perda',['loss','val_loss']),(b,'Curvas de acurácia',['accuracy','val_accuracy'])]:
        with c,st.container(border=True):
            st.subheader(titulo)
            ch=[k for k in cols if k in h]
            if not ch: st.caption('Sem histórico disponível.'); continue
            df=h[['epoca']+ch].rename(columns=COLS).melt('epoca',var_name='Série',value_name='Valor')
            chart=alt.Chart(df).mark_line(strokeWidth=2.3).encode(x=alt.X('epoca:Q',title='Época'),y=alt.Y('Valor:Q',title=None),color=alt.Color('Série:N',scale=alt.Scale(domain=[COLS[k] for k in ch],range=[VERDE,AZUL][:len(ch)]),legend=alt.Legend(orient='bottom')),tooltip=['epoca','Série',alt.Tooltip('Valor:Q',format='.4f')]).properties(height=225).interactive(); grafico(chart)
    if 'gradientes' in h:
        st.subheader('Norma do gradiente por camada')
        g=pd.DataFrame(h.gradientes.tolist(),index=h.epoca).rename(columns=lambda c:f'Camada {c+1}').reset_index().melt('epoca',var_name='Camada',value_name='Norma')
        chart=alt.Chart(g).mark_line().encode(x=alt.X('epoca:Q',title='Época'),y=alt.Y('Norma:Q'),color=alt.Color('Camada:N',legend=alt.Legend(orient='bottom')),tooltip=['epoca','Camada','Norma']).properties(height=230).interactive(); grafico(chart)
    if {'accuracy','val_accuracy','loss','val_loss'}.issubset(h):
        ult=h.iloc[-1]; dif=ult.accuracy-ult.val_accuracy
        st.caption(f'Diferença treino − validação na última época: {dif*100:+.2f} p.p. Uma divergência persistente das curvas pode sinalizar sobreajuste; não constitui diagnóstico isolado.')


def comparacao_curvas(chaves,dados,indicador):
    linhas=[]
    for k in chaves:
        for h in dados.get(k,{}).get('historico',[]):
            if indicador in h: linhas.append({'Época':h['epoca'],'Modelo':nome_modelo(k),'Valor':h[indicador]})
    if linhas:
        chart=alt.Chart(pd.DataFrame(linhas)).mark_line(strokeWidth=2).encode(x='Época:Q',y=alt.Y('Valor:Q',title=COLS[indicador]),color=alt.Color('Modelo:N',legend=alt.Legend(orient='bottom',labelLimit=300)),tooltip=['Modelo','Época',alt.Tooltip('Valor:Q',format='.4f')]).properties(height=290).interactive(); grafico(chart)
    else: st.info('Não há curvas registradas para esta comparação.')


def experimentos():
    cabecalho('Laboratório de experimentos','Compare arquiteturas, estratégias de treinamento e resultados registrados para cada requisito da disciplina.')
    dados=registros(); total=sum('metricas' in dados.get(k,{}) for k in set(sum(GRUPOS.values(),[])))
    a,b,c=st.columns(3); a.metric('Modelos avaliados',total); b.metric('Áreas de estudo',len(GRUPOS)); c.metric('Modelos com curvas',sum(bool(v.get('historico')) for v in dados.values()))
    st.session_state.setdefault('grupo_exp','Fundamentos neurais')
    for i in range(0,len(GRUPOS),3):
        for col,g in zip(st.columns(3),list(GRUPOS)[i:i+3]):
            with col,st.container(border=True):
                st.markdown(f'**{g}**'); st.caption(DESCRICOES[g]); n=sum('metricas' in dados.get(k,{}) for k in GRUPOS[g]); st.caption(f'{n}/{len(GRUPOS[g])} modelos avaliados')
                st.button('Explorar',key=f'exp_{g}',use_container_width=True,type='primary' if st.session_state.grupo_exp==g else 'secondary',on_click=lambda g=g:st.session_state.update(grupo_exp=g))
    grupo=st.session_state.grupo_exp; chaves=GRUPOS[grupo]; tabela=tabela_resultados(chaves,dados)
    st.subheader(grupo); st.write(DESCRICOES[grupo]); st.dataframe(tabela,hide_index=True,use_container_width=True)
    st.download_button('Baixar comparação em CSV',tabela.to_csv(index=False).encode('utf-8-sig'),'comparacao.csv','text/csv')
    d=tabela.dropna(subset=['Acurácia (%)']);
    if not d.empty:
        with st.container(border=True):
            st.markdown('**Comparação no conjunto de teste**'); barras(d,'Modelo','Acurácia (%)',ordem=d.Modelo.tolist(),horizontal=True)
    if grupo=='Fundamentos neurais' and 'xor' in dados:
        st.subheader('Demonstração do XOR'); st.write('O perceptron simples possui fronteira linear. A rede multicamadas permite representar o problema não linear.')
        x=pd.DataFrame(dados['xor']).rename(columns={'entradas':'Entradas','esperado':'Esperado','perceptron':nome_modelo('perceptron'),'mlp':'MLP (Tanh)'}); st.dataframe(x,hide_index=True,use_container_width=True)
    if grupo=='Comparação de frameworks':
        st.caption('Linhas de código: contagem física dos arquivos de arquitetura, sem linhas vazias ou comentários isolados; não mede complexidade.')
        linhas=[]
        for k in chaves:
            p=RAIZ/'modelos'/f'{k}.py'; n=sum(bool(l.strip()) and not l.lstrip().startswith('#') for l in p.read_text().splitlines()); linhas.append({'Modelo':nome_modelo(k),'Linhas de arquitetura':n})
        st.dataframe(pd.DataFrame(linhas),hide_index=True)
    if grupo=='Transferência de aprendizado': st.caption('Consumo energético não foi medido. Tempo e tamanho não são medição direta de energia.')
    st.subheader('Comparar evolução dos modelos'); indicador=st.selectbox('Indicador por época',list(COLS),format_func=COLS.get,key='curva_comparar'); comparacao_curvas(chaves,dados,indicador)
    executados=[k for k in chaves if 'metricas' in dados.get(k,{})]
    if executados:
        k=st.selectbox('Detalhar modelo',executados,format_func=nome_modelo,key=f'detalhe_{grupo}'); curvas(dados[k])
    else: st.info('Os resultados aparecerão após o treinamento correspondente. Nenhuma métrica foi estimada.')


def matriz_confusao(met):
    labels=list(met['classes']); labels=[material(k)[0] if k.lower() in ['paper','cardboard','plastic','glass','metal','trash','organic'] else k for k in labels]; mat=np.asarray(met['matriz']); fig,ax=plt.subplots(figsize=(6,3.5 if len(labels)<4 else 4.5),layout='constrained'); fig.patch.set_facecolor('white'); ax.imshow(mat,cmap='Greens'); ax.set_xticks(range(len(labels)),labels,rotation=25,ha='right',fontsize=8); ax.set_yticks(range(len(labels)),labels,fontsize=8); ax.set(xlabel='Classe prevista',ylabel='Classe real');
    for i in range(len(labels)):
        for j in range(len(labels)): ax.text(j,i,int(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>mat.max()*.55 else '#293b36',fontsize=10)
    st.pyplot(fig); plt.close(fig)


def interpretacao_imagem():
    f=EXP/'interpretacao_imagem.npz'
    if not f.exists(): st.info('Treine a CNN TensorFlow para gerar os mapas de interpretação.'); return
    with np.load(f) as d:
        st.subheader('Filtros e mapas de características da primeira camada'); fig,axs=plt.subplots(2,6,figsize=(9,3));
        for i in range(6):
            f=d['filtros'][:,:,:,i]; axs[0,i].imshow((f-f.min())/(f.max()-f.min()+1e-9)); axs[1,i].imshow(d['mapas'][:,:,i],cmap='viridis'); axs[0,i].axis('off'); axs[1,i].axis('off')
        st.pyplot(fig); plt.close(fig)
        st.write(f"Classe real: {material(str(d['esperado']))[0]} · Classe prevista: {material(str(d['previsto']))[0]}")
        fig,ax=plt.subplots(figsize=(4,4)); im=d['imagem']; h,w=im.shape[:2]; ax.imshow(im); ax.imshow(d['cam'],extent=(0,w,h,0),cmap='jet',alpha=.45); ax.axis('off'); st.pyplot(fig); plt.close(fig)
        st.caption('Grad-CAM indica regiões relevantes para a decisão, mas não prova causalidade.')


def avaliacao():
    cabecalho('Avaliação dos modelos','Explore métricas de teste, erros, interpretação e diferenças entre grupos de dados.')
    dados=registros(); todos=list(dict.fromkeys(sum(GRUPOS.values(),[])))
    categorias={'Todos':todos,'Coleta urbana':GRUPOS['Fundamentos neurais'],'Descarte consciente':list(dict.fromkeys(GRUPOS['Visão computacional']+GRUPOS['Comparação de frameworks']+GRUPOS['Transferência de aprendizado'])),'Ouvidoria cidadã':GRUPOS['Linguagem natural']}
    a,b=st.columns([1,2]); cat=a.selectbox('Área de aplicação',list(categorias)); k=b.selectbox('Modelo avaliado',categorias[cat],format_func=lambda k:nome_modelo(k)+(' · sem resultados' if 'metricas' not in dados.get(k,{}) else ''),key=f'av_modelo_{cat}')
    r=dados.get(k,{}); met=r.get('metricas')
    if not met: st.info('Este modelo ainda não possui avaliação registrada. Execute seu treinamento.'); return
    for c, n, chave in zip(st.columns(4),['Acurácia','Precisão macro','Recall macro','F1 macro'],['accuracy','precision_macro','recall_macro','f1_macro']): c.metric(n,f'{met[chave]:.2%}')
    st.caption('Resultados do conjunto de teste. Precisão, recall e F1 macro dão o mesmo peso a cada classe.')
    t1,t2,t3,t4=st.tabs(['Desempenho por classe','Treinamento e ROC','Interpretação e erros','Equidade e limites'])
    with t1:
        a,b=st.columns(2)
        with a,st.container(border=True): st.subheader('Matriz de confusão'); matriz_confusao(met)
        with b,st.container(border=True):
            st.subheader('Indicadores por categoria'); df=pd.DataFrame(met['classes']).T.rename(columns={'precision':'Precisão','recall':'Recall','f1':'F1'}); df.index.name='Categoria'; st.dataframe(df.style.format('{:.2%}'),use_container_width=True)
            st.caption(f"Amostras de teste: {int(np.asarray(met['matriz']).sum())}")
    with t2:
        curvas(r)
        if 'roc' in met:
            st.subheader(f"Curva ROC · AUC {met['auc']:.3f}"); d=pd.DataFrame({'FPR':met['roc']['fpr'],'TPR':met['roc']['tpr']}); c=alt.Chart(d).mark_line(color=VERDE,strokeWidth=2).encode(x=alt.X('FPR:Q',title='Taxa de falsos positivos'),y=alt.Y('TPR:Q',title='Taxa de verdadeiros positivos'),tooltip=['FPR','TPR']).properties(height=270); grafico(c)
        else: st.caption('ROC binária não registrada para este modelo.')
    with t3:
        if k=='cnn_tf': interpretacao_imagem()
        elif k in GRUPOS['Linguagem natural']: st.caption('A Ouvidoria exibe oclusão de palavras e, para o Transformer, a matriz real de atenção entre tokens.')
        if 'erros' in r:
            st.subheader('Exemplos de erros registrados')
            if r['erros']: st.dataframe(pd.DataFrame(r['erros']),hide_index=True,use_container_width=True)
            else: st.caption('Nenhum erro registrado neste conjunto de teste. Isso não garante generalização.')
        else: st.caption('Exemplos individuais de erro não foram registrados para este modelo.')
    with t4:
        for chave, titulo in [('vies_bairro','Desempenho por região'),('vies_estilo','Desempenho por estilo de escrita')]:
            if chave in r:
                st.subheader(titulo); df=pd.DataFrame([{'Subgrupo':g,'Amostras':v['n'],'Acurácia':v['accuracy'],'F1 macro':v['f1_macro']} for g,v in r[chave].items()]); st.dataframe(df.style.format({'Acurácia':'{:.2%}','F1 macro':'{:.2%}'}),hide_index=True,use_container_width=True)
        st.info('Dados sintéticos e bases de imagens controladas não comprovam desempenho nem equidade em situações reais. Decisões de atendimento devem ter supervisão humana.')
        verificacoes={k:v for k,v in dados.items() if 'verific' in k or k.startswith('reproducao_')}
        if verificacoes:
            with st.expander('Verificação de reprodutibilidade'): st.json(verificacoes)
        else: st.caption('Verificação de reprodutibilidade ainda não registrada nesta versão.')


def etica():
    cabecalho('Transparência e responsabilidade','Entenda como o sistema utiliza dados, suas limitações e os cuidados para uma inteligência artificial responsável.')
    st.info('Projeto acadêmico de uma cidade fictícia. Não é um canal oficial nem substitui decisões de profissionais.')
    a,b,c=st.columns(3)
    for col,t,d in [(a,'Privacidade','Não informe dados pessoais reais.'),(b,'Equidade','Avalie diferenças entre regiões e estilos de escrita.'),(c,'Revisão humana','Previsões podem falhar e precisam de verificação.')]:
        with col,st.container(border=True): st.subheader(t); st.write(d)
    with st.expander('Triagem de urgência — avaliação demonstrativa'):
        from dominio.urgencia import avaliar_exemplos
        r=avaliar_exemplos(); st.caption(r['limite']); st.dataframe(pd.DataFrame(r['exemplos']),hide_index=True); st.write('Acurácia nesta pequena amostra:',f"{r['metricas']['accuracy']:.1%}"); st.caption('Negação, ironia e expressões não previstas podem gerar erros. Revisão humana indispensável.')
    t1,t2,t3=st.tabs(['Ficha do modelo','Estudo de caso (ENADE)','Origem dos dados'])
    for tab,arq in [(t1,RAIZ/'MODEL_CARD.md'),(t2,RAIZ/'relatorio'/'ESTUDO_CASO.md'),(t3,RAIZ/'dados'/'README.md')]:
        with tab:
            if arq.exists(): st.markdown(arq.read_text(encoding='utf8')); st.download_button('Baixar documento',arq.read_bytes(),arq.name,'text/markdown',key=f'doc_{arq.name}')
            else: st.info('Documento ainda não disponível.')
