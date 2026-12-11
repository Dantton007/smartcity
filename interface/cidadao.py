import io
import hashlib
import html
from datetime import datetime
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import altair as alt
import streamlit as st
from dominio.dados import BAIRROS, TEMAS
from dominio import inferencia
from dominio.urgencia import detectar
from treino.comum import EXP
from interface.config import ZONAS, DIAS, IMAGEM, TEXTO, COLETA, MATERIAIS, nome_modelo, material, VERDE
from interface.dados_ui import painel, automatico, tem_pesos
from interface.visual import cabecalho, barras, grafico, probabilidades, erro, navegar


def escolher_zona(chave, todas=False):
    if todas:
        st.caption('Selecione as regiões que deseja acompanhar.')
        colunas = st.columns(5)
        selecionadas = []
        for c, (zona, cor) in zip(colunas, ZONAS.items()):
            with c:
                estado=f'{chave}_estado_{zona}'
                st.session_state.setdefault(estado, True)
                ativo=st.session_state[estado]
                k=f'{chave}_{zona}'
                st.markdown(f'<style>.st-key-{k} button {{background:{cor if ativo else "#fff"}!important;color:{"#fff" if ativo else cor}!important;border:1px solid {cor}!important;}} .st-key-{k} button:hover {{opacity:.82;}}</style>',unsafe_allow_html=True)
                st.button(zona, key=k, icon=':material/check:' if ativo else None, use_container_width=True, on_click=lambda k=estado:st.session_state.update({k:not st.session_state[k]}))
                if ativo: selecionadas.append(zona)
        return selecionadas
    return st.selectbox('Região da cidade', BAIRROS, key=chave)


def seletor_modelo(tipos, chave):
    with st.expander('Opções de análise', expanded=False):
        m = st.selectbox('Modelo de inteligência artificial', ['auto']+tipos, format_func=lambda t: nome_modelo(t) + (' · sem pesos' if t!='auto' and not tem_pesos(t) else ''), key=chave)
        st.caption('A análise automática usa a acurácia de validação da última época registrada. Se não houver métricas, usa o primeiro modelo com pesos.')
    return automatico(tipos) if m=='auto' else m


def inicio():
    cabecalho('Início', 'Acompanhe as necessidades da cidade e encontre maneiras de contribuir para um ambiente mais limpo, organizado e acolhedor.')
    st.markdown('<div class="sc-hero"><strong>Uma cidade melhor começa com pequenas atitudes.</strong><p>Informe problemas, descubra como descartar resíduos e acompanhe os serviços urbanos.</p></div>', unsafe_allow_html=True)
    for c, p, n, i in zip(st.columns(3), ['residuos','ouvidoria','coleta'], ['Descartar resíduos','Relatar um problema','Consultar coleta'], ['recycling','forum','local_shipping']):
        c.button(n, icon=f':material/{i}:', use_container_width=True, on_click=navegar, args=(p,), key=f'atalho_{p}')
    st.subheader('Painel da cidade')
    df = painel(st.session_state.get('reclamacoes', []))
    with st.container(border=True):
        st.markdown('**Filtrar por região**')
        zonas = escolher_zona('painel_zona', True)
        temas = st.multiselect('Filtrar por tema (opcional)', TEMAS, default=TEMAS, key='painel_temas')
        d = df[df.bairro.isin(zonas)&df.tema.isin(temas)]
    for c, n, v in zip(st.columns(3), ['Relatos encontrados','Regiões com registros','Temas registrados'], [len(d), d.bairro.nunique(), d.tema.nunique()]):
        c.metric(n, v)
    a,b = st.columns(2)
    with a, st.container(border=True):
        st.subheader('Relatos por região')
        z = d.bairro.value_counts().reindex(zonas, fill_value=0).rename_axis('Região').reset_index(name='Relatos')
        barras(z,'Região','Relatos',ZONAS,zonas)
    with b, st.container(border=True):
        st.subheader('Relatos por tema')
        t = d.tema.value_counts().rename_axis('Tema').reset_index(name='Relatos')
        barras(t,'Tema','Relatos',ordem=t.Tema.tolist(),horizontal=True)
    st.subheader('Registros da cidade')
    st.caption('Os registros da base não possuem data nem situação de atendimento. Novos relatos são demonstrativos e ficam apenas nesta sessão.')
    with st.container(border=True):
        a,b = st.columns([2,1])
        busca = a.text_input('Pesquisar ocorrência', placeholder='Ex.: iluminação, praça, lixo')
        origem = b.selectbox('Origem dos registros', ['Todas','Base demonstrativa','Registro da sessão'])
        if busca.strip():
            d = d[d.texto.str.contains(busca,case=False,regex=False,na=False)]
        if origem!='Todas': d = d[d.origem==origem]
        d = d.iloc[::-1]
        st.caption(f'{len(d)} registros encontrados')
        if not d.empty:
            por = 8; paginas = max(1,(len(d)+por-1)//por)
            pagina = st.number_input('Página de registros',1,paginas,1,key=f'pagina_registros_{paginas}')
            for _, r in d.iloc[(pagina-1)*por:pagina*por].iterrows():
                cor=ZONAS.get(r.bairro,VERDE)
                data=r.get('data',''); data = f' · {html.escape(str(data))}' if pd.notna(data) and data else ''
                prioridade = ' · Possível urgência' if r.get('prioridade') == 'Possível urgência' else ''
                st.markdown(f'<div class="sc-record"><p>{html.escape(str(r.texto))}</p><span class="sc-zone" style="color:{cor};border-color:{cor};background:{cor}12">{html.escape(str(r.bairro))}</span> &nbsp; <small>{html.escape(str(r.tema))} · {html.escape(str(r.origem))}{data}{prioridade}</small></div>',unsafe_allow_html=True)
            st.download_button('Baixar registros filtrados',d[['bairro','tema','texto','origem']].to_csv(index=False).encode('utf-8-sig'),'registros.csv','text/csv')
        else: st.info('Nenhum registro corresponde aos filtros.')


def resultado_imagem(resultado, tipo):
    im, classes, p, cam = resultado
    idx = int(np.argmax(p)); nome,cor,coletor,guia = material(classes[idx])
    a,b = st.columns([1,2])
    with a: st.image(im,caption='Imagem processada pela rede',width=180)
    with b:
        st.caption(nome_modelo(tipo)); st.subheader(nome)
        st.metric('Nível de confiança do modelo',f'{max(p):.1%}')
        if max(p)<.65: st.warning('O modelo demonstrou baixa confiança. Confira o material antes de descartar.')
        st.markdown(f'<span class="sc-zone" style="color:{cor};border-color:{cor};background:{cor}12">Coletor: {html.escape(coletor)}</span>',unsafe_allow_html=True)
        st.write(guia); st.caption('Siga as orientações de coleta do seu município. A foto não comprova reciclabilidade.')
    with st.expander('Entenda o resultado · probabilidades e interpretação'):
        probabilidades([material(c)[0] for c in classes],p)
        if cam is not None:
            fig,ax=plt.subplots(figsize=(3,3)); ax.imshow(im); h,w=im.shape[:2]; ax.imshow(cam,extent=(0,w,h,0),cmap='jet',alpha=.4); ax.axis('off'); st.pyplot(fig); plt.close(fig)
            st.caption('Grad-CAM: regiões que contribuíram para a decisão da CNN.')
        else: st.caption('Grad-CAM disponível na CNN TensorFlow desta versão.')


def residuos():
    cabecalho('Descarte consciente','Descubra o provável material de um resíduo e aprenda como descartá-lo corretamente.')
    st.session_state.setdefault('res_foto_chave',0)
    chave=st.session_state.res_foto_chave
    a,b=st.columns([1,1],gap='large')
    with a, st.container(border=True):
        st.subheader('1. Envie uma imagem')
        origem=st.segmented_control('Origem da imagem',['Galeria','Arquivo','Câmera'],default='Galeria',key='res_origem',selection_mode='single') or 'Galeria'
        if origem=='Câmera':
            st.caption('Autorize a câmera do dispositivo. No celular, o navegador precisa permitir acesso seguro.')
            arq=st.camera_input('Tirar foto',key=f'cam_{chave}')
        else:
            st.caption('Escolha uma foto salva. O seletor de galeria ou de arquivos depende do dispositivo.')
            arq=st.file_uploader('Selecionar imagem',type=['jpg','jpeg','png','webp'],key=f'foto_{origem}_{chave}')
        dados=arq.getvalue() if arq else None
        if dados:
            try:
                foto=ImageOps.exif_transpose(Image.open(io.BytesIO(dados))).convert('RGB'); foto.thumbnail((1600,1600)); buffer=io.BytesIO(); foto.save(buffer,format='PNG'); dados=buffer.getvalue(); foto.thumbnail((600,420)); st.image(foto,caption='Prévia da foto',use_container_width=True)
            except (OSError,ValueError,Image.DecompressionBombError):
                st.error('Não foi possível abrir a imagem. Escolha outro arquivo.'); dados=None
        if st.button('Remover imagem / nova análise',icon=':material/refresh:',key='res_limpar'):
            st.session_state.res_foto_chave+=1; st.session_state.pop('res_resultado',None); st.rerun()
    with b, st.container(border=True):
        st.subheader('2. Analise o resíduo')
        st.write('Utilize uma imagem com apenas um material, boa iluminação e fundo sem muitos objetos.')
        tipo=seletor_modelo(IMAGEM,'res_modelo')
        st.caption(f'Modelo selecionado: {nome_modelo(tipo)}' if tipo else 'Nenhum modelo de imagem treinado está disponível.')
        comparar=st.checkbox('Comparar todos os modelos disponíveis',key='res_comparar')
        sig=(hashlib.sha256(dados).hexdigest() if dados else '',tipo,comparar)
        disponiveis=[m for m in IMAGEM if tem_pesos(m)]
        if st.button('Analisar resíduo',type='primary',icon=':material/document_scanner:',use_container_width=True,disabled=not dados or not tipo or not tem_pesos(tipo)):
            resultados={}; falhas={}
            with st.spinner('Analisando a imagem...'):
                for m in ([tipo]+[x for x in disponiveis if x!=tipo] if comparar else [tipo]):
                    try: resultados[m]=inferencia.imagem(io.BytesIO(dados),m)
                    except Exception as exc: falhas[m]=str(exc)
            st.session_state.res_resultado=(sig,resultados,falhas)
            if tipo in resultados:
                _,classes,p,_=resultados[tipo]
                st.session_state.setdefault('historico_res',[]).append({'Material':material(classes[int(np.argmax(p))])[0],'Modelo':nome_modelo(tipo),'Confiança':f'{max(p):.1%}'})
        if not tipo or not tem_pesos(tipo):
            st.info('O modelo selecionado ainda não está disponível. Execute o treinamento para habilitar a análise.')
            with st.expander('Preparar os modelos de imagem'):
                st.code('python dados/baixar_residuos.py\npython -m treino.treinar visao --epocas 10\npython -m treino.treinar transferencia --epocas 10',language='bash')
    r=st.session_state.get('res_resultado')
    if r and r[0]==sig:
        _,resultados,falhas=r
        for m, msg in falhas.items(): erro(f'{nome_modelo(m)}: {msg}','visao' if m.startswith('cnn') else 'transferencia')
        if tipo in resultados:
            with st.container(border=True):
                st.subheader('3. Orientação de descarte'); resultado_imagem(resultados[tipo],tipo)
        if comparar and resultados:
            st.subheader('Comparação de modelos')
            st.dataframe(pd.DataFrame([{'Modelo':nome_modelo(m),'Material':material(v[1][int(np.argmax(v[2]))])[0],'Confiança':f'{max(v[2]):.1%}'} for m,v in resultados.items()]),hide_index=True,use_container_width=True)
    st.subheader('Guia rápido de descarte')
    st.caption('O guia inclui materiais informativos que podem não existir nas classes do modelo treinado.')
    for i in range(0,len(MATERIAIS),3):
        for col,(nome,cor,coletor,guia) in zip(st.columns(3),list(MATERIAIS.values())[i:i+3]):
            with col,st.container(border=True):
                st.markdown(f'<span class="sc-zone" style="color:{cor};border-color:{cor};background:{cor}12">{nome} · {coletor}</span>',unsafe_allow_html=True); st.write(guia)
    with st.expander('Histórico de análises nesta sessão'):
        st.dataframe(pd.DataFrame(st.session_state.get('historico_res',[])),hide_index=True,use_container_width=True)


def ouvidoria():
    cabecalho('Ouvidoria cidadã','Conte o que precisa melhorar em sua região. A inteligência artificial sugere a secretaria responsável.')
    with st.container(border=True):
        bairro=escolher_zona('ouvi_zona'); frase=st.text_area('Descreva o problema',placeholder='Ex.: a iluminação da praça está apagada há vários dias.',height=130,max_chars=1500,key='ouvi_texto')
        st.caption('Não informe nomes, documentos, telefones ou endereços pessoais.')
        tipo=seletor_modelo(TEXTO,'ouvi_modelo'); sig=(bairro,frase,tipo)
        if st.button('Analisar relato',type='primary',disabled=not frase.strip() or not tipo or not tem_pesos(tipo),icon=':material/search:'):
            try:
                with st.spinner('Analisando o relato...'): classes,p,imp=inferencia.texto(frase,tipo)
                st.session_state.ouvi_result=(sig,classes,p,imp); st.session_state.ouvi_registrado=False
            except Exception as exc: erro(exc,'texto')
        if not tipo or not tem_pesos(tipo): st.info('Modelo indisponível. Execute o treinamento de texto.')
    if frase.strip():
        prioridade=detectar(frase)
        if prioridade['possivel_urgencia']:
            st.warning('Possível situação urgente. Se houver risco imediato, procure os canais oficiais de emergência; não aguarde esta aplicação.')
            st.caption('Sinais identificados: '+', '.join(prioridade['sinais']))
        else:
            st.caption('Nenhum sinal de urgência reconhecido pelas regras. Isso não exclui uma emergência.')
        st.caption('Triagem auxiliar por regras de linguagem, sujeita a erros.')
    r=st.session_state.get('ouvi_result')
    if r and r[0]==sig:
        _,classes,p,imp=r; idx=int(np.argmax(p))
        with st.container(border=True):
            st.caption('Encaminhamento sugerido'); st.subheader(classes[idx]); st.metric('Confiança estimada',f'{max(p):.1%}'); st.caption(nome_modelo(tipo))
            if max(p)<.65: st.warning('Baixa confiança. É necessária revisão humana.')
            with st.expander('Entenda a classificação'):
                probabilidades(classes,p); st.dataframe(pd.DataFrame(imp,columns=['Palavra','Variação da probabilidade por oclusão']),hide_index=True,use_container_width=True)
                if tipo=='transformer':
                    try:
                        palavras,matriz=inferencia.atencao(frase)
                        fig,ax=plt.subplots(figsize=(8,5),layout='constrained'); mapa=ax.imshow(matriz,cmap='Greens',vmin=0); fig.colorbar(mapa,ax=ax)
                        ax.set_xticks(range(len(palavras)),palavras,rotation=60,ha='right',fontsize=7); ax.set_yticks(range(len(palavras)),palavras,fontsize=7); ax.set(xlabel='Palavra observada',ylabel='Palavra de origem',title='Atenção média entre cabeças'); st.pyplot(fig); plt.close(fig)
                        st.caption('Pesos reais de atenção do Transformer. Indicam relações internas entre tokens, não causalidade ou importância garantida.')
                    except Exception as exc: st.info(f'Atenção indisponível: {exc}')
            confirmado=st.session_state.get('ouvi_registrado',False)
            if st.button('Registrar relato na sessão',type='primary',disabled=confirmado):
                st.session_state.setdefault('reclamacoes',[]).append({'texto':frase,'bairro':bairro,'tema':classes[idx],'classe':idx,'estilo':'não informado','prioridade':'Possível urgência' if detectar(frase)['possivel_urgencia'] else 'Sem sinal identificado','data':datetime.now().strftime('%d/%m/%Y %H:%M')}); st.session_state.ouvi_registrado=True; st.rerun()
            if confirmado: st.success('Relato registrado na sessão. Nenhum encaminhamento oficial foi realizado.')
    st.caption('Este sistema é uma demonstração acadêmica, não um canal oficial de atendimento.')


def coleta():
    cabecalho('Coleta urbana','Simule a demanda de coleta de resíduos de uma região e explore diferentes cenários.')
    a,b=st.columns([1,1],gap='large')
    with a,st.container(border=True):
        st.subheader('Informações da região')
        bairro=escolher_zona('coleta_zona'); pop=st.number_input('População estimada',1000,30000,15000,step=100,key='coleta_pop'); dia=st.selectbox('Dia da semana',range(7),format_func=lambda d: DIAS[d],key='coleta_dia'); evento=(st.segmented_control('Haverá evento público?', ['Não','Sim'],default='Não',key='coleta_evento')=='Sim')
        st.caption('População e condições são hipóteses para simulação, não dados reais da cidade.')
    with b,st.container(border=True):
        st.subheader('Planejar a coleta')
        tipo=seletor_modelo(COLETA,'coleta_modelo')
        st.caption(nome_modelo(tipo) if tipo else 'Nenhum modelo disponível')
        compar=st.checkbox('Comparar modelos e cenários',key='coleta_comparar'); semanal=st.checkbox('Simular os sete dias da semana',key='coleta_semana')
        sig=(bairro,pop,dia,evento,tipo,compar,semanal)
        if st.button('Prever demanda de coleta',type='primary',use_container_width=True,icon=':material/local_shipping:',disabled=not tipo or not tem_pesos(tipo)):
            try:
                classe,prob=inferencia.coleta(pop,dia,evento,bairro,tipo); comparacoes=[]; semana=[]; cenarios=[]; regioes=[]
                if compar:
                    for m in COLETA:
                        if tem_pesos(m):
                            c,p=inferencia.coleta(pop,dia,evento,bairro,m); comparacoes.append({'Modelo':nome_modelo(m),'Demanda':'Alta' if c else 'Baixa','Probabilidade de demanda alta':None if p is None else f'{p:.1%}'})
                    for e in [False,True]:
                        c,p=inferencia.coleta(pop,dia,e,bairro,tipo); cenarios.append({'Cenário':'Com evento' if e else 'Sem evento','Demanda':'Alta' if c else 'Baixa','Probabilidade':None if p is None else f'{p:.1%}'})
                    for z in BAIRROS:
                        c,p=inferencia.coleta(pop,dia,evento,z,tipo); regioes.append({'Região':z,'Demanda':'Alta' if c else 'Baixa','Probabilidade':None if p is None else f'{p:.1%}'})
                if semanal:
                    for d in range(7):
                        c,p=inferencia.coleta(pop,d,evento,bairro,tipo); semana.append({'Dia':DIAS[d],'Demanda':'Alta' if c else 'Baixa','Probabilidade':None if p is None else f'{p:.1%}'})
                st.session_state.coleta_result=(sig,classe,prob,comparacoes,semana,cenarios,regioes)
                st.session_state.setdefault('historico_coleta',[]).append({'Região':bairro,'Dia':DIAS[dia],'Modelo':nome_modelo(tipo),'Demanda':'Alta' if classe else 'Baixa'})
            except Exception as exc: erro(exc,'fundamentos')
        def limpar_coleta():
            for k in ['coleta_result','coleta_zona','coleta_pop','coleta_dia','coleta_evento','coleta_modelo','coleta_comparar','coleta_semana']:
                st.session_state.pop(k,None)
        st.button('Nova simulação',icon=':material/refresh:',on_click=limpar_coleta)
    r=st.session_state.get('coleta_result')
    if r and r[0]==sig:
        _,classe,prob,comparacoes,semana,cenarios,regioes=r
        with st.container(border=True):
            st.subheader('Resultado da previsão')
            if classe: st.warning('Alta demanda · avalie a necessidade de reforçar a coleta e monitorar pontos de acúmulo.')
            else: st.success('Baixa demanda · avalie a manutenção da operação regular.')
            if prob is not None: st.metric('Probabilidade estimada de alta demanda',f'{prob:.1%}')
            else: st.caption('O Perceptron fornece a classe, sem probabilidade calibrada.')
            st.caption(f'{bairro} · {DIAS[dia]} · {nome_modelo(tipo)}')
            if comparacoes: st.markdown('**Comparação entre modelos**'); st.dataframe(pd.DataFrame(comparacoes),hide_index=True,use_container_width=True)
            if cenarios: st.markdown('**Impacto simulado de eventos**'); st.dataframe(pd.DataFrame(cenarios),hide_index=True,use_container_width=True)
            if regioes: st.markdown('**Comparação entre regiões (mesma população e condições)**'); st.dataframe(pd.DataFrame(regioes),hide_index=True,use_container_width=True)
            if semana: st.markdown('**Simulação semanal**'); st.dataframe(pd.DataFrame(semana),hide_index=True,use_container_width=True)
    with st.expander('Histórico de previsões nesta sessão'):
        st.dataframe(pd.DataFrame(st.session_state.get('historico_coleta',[])),hide_index=True,use_container_width=True)


def grupos():
    cabecalho('Problemas parecidos','Reunimos relatos semelhantes para ajudar a identificar necessidades recorrentes na cidade.','Agrupamento inteligente de relatos (Embeddings e PCA)')
    f=EXP/'embeddings.csv'
    if not f.exists(): erro('Embeddings ainda não gerados','texto'); return
    df=pd.read_csv(f); df['Tema']=df.classe.map(dict(enumerate(TEMAS))); df['Grupo']=df.grupo.map(lambda g:f'Grupo {int(g)+1}')
    for c,n,v in zip(st.columns(3),['Relatos analisados','Grupos encontrados','Regiões presentes'],[len(df),df.grupo.nunique(),df.bairro.nunique()]): c.metric(n,v)
    with st.container(border=True):
        st.subheader('Mapa de semelhança dos relatos'); st.caption('Cada ponto é um relato. Pontos próximos tendem a ter representações semelhantes; os grupos não são bairros geográficos.')
        opcoes=sorted(df.Grupo.unique()); selecao=st.multiselect('Grupos visíveis',opcoes,default=opcoes)
        d=df[df.Grupo.isin(selecao)]
        chart=alt.Chart(d).mark_circle(size=48,opacity=.68).encode(x=alt.X('pca1:Q',title='Componente principal 1'),y=alt.Y('pca2:Q',title='Componente principal 2'),color=alt.Color('Grupo:N',scale=alt.Scale(domain=opcoes,range=['#397CA3','#39845C','#B77A32','#8063A5','#AD5948'][:len(opcoes)]),legend=alt.Legend(orient='bottom')),tooltip=['Grupo','bairro','Tema','texto']).properties(height=330).interactive(); grafico(chart)
        st.caption('PCA reduz a representação dos textos a duas dimensões. A projeção perde parte da informação original.')
    with st.container(border=True):
        st.subheader('O que os grupos revelam')
        linhas=[]
        for g, sub in df.groupby('Grupo'):
            linhas.append({'Grupo':g,'Relatos':len(sub),'Tema mais frequente':sub.Tema.mode().iloc[0],'Região mais frequente':sub.bairro.mode().iloc[0]})
        st.dataframe(pd.DataFrame(linhas),hide_index=True,use_container_width=True)
        g=st.selectbox('Explorar grupo',opcoes); st.dataframe(df.loc[df.Grupo==g,['texto','bairro','Tema']].rename(columns={'texto':'Relato','bairro':'Região'}),hide_index=True,use_container_width=True)
    with st.container(border=True):
        st.subheader('Buscar relatos semelhantes'); frase=st.text_input('Descreva um problema para buscar na base',max_chars=1500)
        if st.button('Buscar relatos',type='primary',disabled=not frase.strip()):
            try:
                import torch
                from modelos.pipeline_texto import codificar
                from modelos.embeddings import similares
                m,v=inferencia.carregar_texto('transformer')
                with torch.no_grad(): q=m.representar(torch.tensor(codificar([frase],v)))[0].numpy()
                matriz=np.load(EXP/'embeddings.npy'); assert len(matriz)==len(df),'Base e vetores incompatíveis.'
                ids,s=similares(matriz,q); d=df.iloc[ids][['texto','bairro','Tema']].copy(); d['Similaridade de cosseno']=s; st.dataframe(d.rename(columns={'texto':'Relato','bairro':'Região'}),hide_index=True,use_container_width=True)
            except Exception as exc: erro(exc,'texto')
