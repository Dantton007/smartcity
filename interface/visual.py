import html
import streamlit as st
import altair as alt
import pandas as pd
from interface.config import PAGINAS, INTEGRANTES, VERDE, AZUL

CSS = '''<style>
:root {--verde:#28664e;--linha:#dce5dd;--texto:#293b36;--sc-nav-width:240px;}
[data-testid="stAppViewContainer"] {background:#f6f7f2;}
/* A navegação é própria. O contêiner principal mantém o layout nativo do Streamlit. */
[data-testid="stHeader"] {display:none!important;}
[data-testid="stMainBlockContainer"], .block-container {
 box-sizing:border-box!important; width:100%!important; max-width:none!important;
 padding-top:2rem!important; padding-bottom:2rem!important;
 padding-left:calc(var(--sc-nav-width) + clamp(18px, 3.5vw, 52px))!important;
 padding-right:clamp(18px, 3.5vw, 52px)!important;
 transition:padding-left .18s ease;
}
.st-key-sc_conteudo {width:100%!important;max-width:1320px!important;margin:0 auto!important;min-width:0!important;}
/* Barra fixa, independente do componente st.sidebar e de seu redimensionamento interno. */
.st-key-sc_menu {
 position:fixed!important; top:0!important; bottom:0!important; left:0!important;
 width:var(--sc-nav-width)!important; min-width:var(--sc-nav-width)!important; max-width:var(--sc-nav-width)!important;
 height:100dvh!important; box-sizing:border-box!important; z-index:1000!important;
 background:#fff!important; border-right:1px solid #dce5dd!important;
 padding:26px 12px 24px!important; overflow-y:auto!important; overflow-x:hidden!important;
 scrollbar-width:thin; transition:width .18s ease,min-width .18s ease,max-width .18s ease;
 display:flex!important; flex-direction:column!important; align-items:stretch!important; gap:0!important;
}
.st-key-sc_menu > [data-testid="stVerticalBlock"]:not([class*="st-key-"]),
.st-key-sc_menu > [data-testid="stVerticalBlockBorderWrapper"]:not([class*="st-key-"]),
.st-key-sc_menu > [data-testid="stVerticalBlockBorderWrapper"]:not([class*="st-key-"]) > [data-testid="stVerticalBlock"]:not([class*="st-key-"]) {
 display:flex!important; flex-direction:column!important; flex:1 0 auto!important; min-height:100%!important; gap:0!important;
}
.st-key-sc_menu [data-testid="stVerticalBlock"] {gap:6px!important;min-width:0!important;}
.st-key-sc_menu [data-testid="stElementContainer"] {min-width:0!important;max-width:100%!important;}
.st-key-sc_menu .st-key-sc_nav_header {position:relative!important; width:100%!important;margin-bottom:26px!important;flex:none!important;}
.st-key-sc_menu .sc-brand {height:44px;display:flex;align-items:center;gap:9px;color:#244b38;font-size:18px;font-weight:750;white-space:nowrap;margin:0 36px 0 0;}
.st-key-sc_menu .sc-brand svg {width:32px;height:32px;flex:none;}
.st-key-sc_menu .st-key-sc_servicos,.st-key-sc_menu .st-key-sc_tecnico {width:100%!important;flex:none!important;}
/* A segunda seção ocupa a parte inferior em telas altas. Em telas baixas a barra rola. */
.st-key-sc_menu .st-key-sc_tecnico {margin-top:auto!important;padding-top:24px!important;}
.st-key-sc_menu .sc-nav-separador {height:1px;background:#e3ebe4;margin:0 5px 8px;}
.st-key-sc_menu [data-testid="stButton"] {width:100%!important;min-width:0!important;}
.st-key-sc_menu [data-testid="stButton"] button {
 position:relative!important;display:flex!important;align-items:center!important;justify-content:flex-start!important;
 width:100%!important;min-width:0!important;height:44px!important;min-height:44px!important;max-height:44px!important;
 box-sizing:border-box!important;padding:0 7px 0 41px!important;text-align:left!important;
 border:1px solid transparent!important;border-radius:8px!important;box-shadow:none!important;
 background:transparent!important;color:#36483e!important;white-space:nowrap!important;
 font-weight:500!important;font-size:13px!important;line-height:1.2!important;
 transition:background .16s ease,color .16s ease!important;
}
.st-key-sc_menu [data-testid="stButton"] button > * {min-width:0!important;text-align:left!important;justify-content:flex-start!important;}
.st-key-sc_menu button [data-testid="stMarkdownContainer"] {width:100%!important;min-width:0!important;text-align:left!important;}
.st-key-sc_menu button p {margin:0!important;padding:0!important;font-size:13px!important;line-height:1.2!important;text-align:left!important;white-space:nowrap!important;overflow:hidden;text-overflow:ellipsis;}
.st-key-sc_menu button:hover {background:#edf4ee!important;color:#28664e!important;box-shadow:none!important;}
.st-key-sc_menu button[kind="primary"] {background:#e5efe7!important;color:#24543e!important;font-weight:650!important;}
.st-key-sc_menu button[kind="primary"]:hover {background:#dbeadd!important;}
.st-key-sc_menu button::before {content:"";position:absolute;left:12px;top:50%;transform:translateY(-50%);width:20px;height:20px;background:currentColor;mask:var(--sc-icon) center/contain no-repeat;-webkit-mask:var(--sc-icon) center/contain no-repeat;pointer-events:none;}
.st-key-sc_menu .st-key-nav_alternar button {color:#28664e!important;}
.st-key-sc_menu .st-key-nav_alternar button [data-testid="stMarkdownContainer"] {position:absolute!important;width:1px!important;height:1px!important;overflow:hidden!important;clip-path:inset(50%)!important;white-space:nowrap!important;}
@media(max-height:640px) {.st-key-sc_menu {padding-top:14px!important;padding-bottom:14px!important;} .st-key-sc_menu .st-key-sc_nav_header {margin-bottom:16px!important;} .st-key-sc_menu .st-key-sc_tecnico {padding-top:16px!important;} }
@media(max-width:760px) {
 [data-testid="stMainBlockContainer"],.block-container {padding-left:calc(68px + 14px)!important;padding-right:14px!important;padding-top:1.5rem!important;}
 .st-key-sc_menu {box-shadow:4px 0 20px #293b3610;}
 h1 {font-size:1.65rem!important;} .sc-hero {padding:16px;}
}
@media(prefers-reduced-motion:reduce) {.st-key-sc_menu,[data-testid="stMainBlockContainer"],.st-key-sc_menu button {transition:none!important;}}
.stButton button,.stDownloadButton button,[data-testid="stFormSubmitButton"] button {border-radius:8px;transition:background .18s,border-color .18s,box-shadow .18s;}
.stButton button:hover,.stDownloadButton button:hover,[data-testid="stFormSubmitButton"] button:hover {box-shadow:0 2px 7px #28664e18;}
button:focus-visible {outline:2px solid #397ca3!important;outline-offset:2px;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:#dce5dd!important;border-radius:12px!important;background:#fff;}
[data-testid="stMetric"] {background:#fff;border:1px solid #dce5dd;border-radius:10px;padding:14px 16px;}
h1,h2,h3 {letter-spacing:-.025em;color:#293b36!important;}
h1 {font-size:2.05rem!important;padding-top:0!important;padding-bottom:.25rem!important;}
h2 {font-size:1.42rem!important;} h3 {font-size:1.12rem!important;}
.sc-intro {color:#52665b;margin:0 0 1.05rem;max-width:780px;font-size:1rem;line-height:1.55;}
.sc-hero {padding:22px 24px;border-radius:12px;border:1px solid #d3e1d5;background:#e9f1e6;margin:0 0 12px;}
.sc-hero strong {font-size:1.4rem;color:#244b38;display:block;margin-bottom:5px;}
.sc-hero p {margin:0;color:#4c6656;}
.sc-footer {border-top:1px solid #dce5dd;margin-top:2.5rem;padding:1.1rem 0;color:#62736a;font-size:.83rem;line-height:1.8;}
.sc-footer strong {color:#28664e;font-size:.95rem;}
.sc-zone {display:inline-block;padding:5px 10px;border:1px solid;border-radius:5px;font-size:.8rem;font-weight:650;margin-bottom:4px;}
.sc-record {padding:.65rem 0;border-bottom:1px solid #e4e9e2;}
.sc-record p {margin:0 0 5px;color:#293b36;line-height:1.45;}
.sc-record small {color:#64766b;}
</style>'''
ICONS = {'inicio':':material/home:', 'residuos':':material/recycling:', 'ouvidoria':':material/forum:', 'coleta':':material/local_shipping:', 'grupos':':material/hub:', 'experimentos':':material/science:', 'avaliacao':':material/monitoring:', 'etica':':material/verified_user:'}

def navegar(pagina):
    atual = st.session_state.get('pagina', 'inicio')
    if atual != pagina:
        st.session_state.setdefault('historico_paginas', []).append(atual)
        st.session_state.pagina = pagina


def voltar():
    h = st.session_state.setdefault('historico_paginas', [])
    st.session_state.pagina = h.pop() if h else 'inicio'


def alternar_barra():
    st.session_state.barra_compacta = not st.session_state.get('barra_compacta', False)


# Ícones de traço, com a mesma coluna e o mesmo tamanho em todas as páginas.
NAV_SVG = {
    'inicio': '<path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-7H9v7H4a1 1 0 0 1-1-1z"/>',
    'residuos': '<path d="m7 6 2-3h5l3 5m-1-4 1 4-4 1M4 10l-2 4 3 5h6m-4-3 4 3-4 3m10-3h3l2-4-3-5m-1 4 1-4 4 1"/>',
    'ouvidoria': '<path d="M4 3h12a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2H8l-5 4V5a2 2 0 0 1 1-2zM21 8v10l-3-2h-6"/>',
    'coleta': '<path d="M3 5h12v12H3zM15 9h4l3 4v4h-7"/><circle cx="7" cy="18" r="2"/><circle cx="18" cy="18" r="2"/>',
    'grupos': '<path d="m12 12-7-7m7 7 7-7m-7 7-7 7m7-7 7 7"/><circle cx="12" cy="12" r="3"/><circle cx="4" cy="4" r="2"/><circle cx="20" cy="4" r="2"/><circle cx="4" cy="20" r="2"/><circle cx="20" cy="20" r="2"/>',
    'experimentos': '<path d="M9 3h6m-5 0v7l-6 9a1 1 0 0 0 1 2h14a1 1 0 0 0 1-2l-6-9V3M8 15h8"/>',
    'avaliacao': '<path d="M3 20v-4m5 4v-7m5 7V9m5 11V5M3 11l5-5 4 2 7-6m-5 0h5v5"/>',
    'etica': '<path d="m12 2 8 3v6c0 5-3 8-8 11-5-3-8-6-8-11V5zM8 12l3 3 5-6"/>',
}


def _icone_css(caminho):
    from urllib.parse import quote
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
           'fill="none" stroke="black" stroke-width="1.7" stroke-linecap="round" '
           'stroke-linejoin="round">' + caminho + '</svg>')
    return 'url("data:image/svg+xml,' + quote(svg, safe='') + '")'


def estilo_barra(compacta):
    largura = 68 if compacta else 240
    css = f'<style>:root {{--sc-nav-width:{largura}px;}}\n'
    for chave, caminho in NAV_SVG.items():
        css += f'.st-key-sc_menu .st-key-nav_{chave} button {{ --sc-icon:{_icone_css(caminho)}; }}\n'
    caminho = ('<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16m4-11 3 3-3 3"/>' if compacta else
               '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16m7-11-3 3 3 3"/>')
    css += f'.st-key-sc_menu .st-key-nav_alternar button {{ --sc-icon:{_icone_css(caminho)}; }}\n'
    css += '''.st-key-sc_menu .st-key-nav_alternar button::before {left:50%;transform:translate(-50%,-50%);width:20px;height:20px;}
'''
    if compacta:
        css += '''
.st-key-sc_menu {padding-left:12px!important;padding-right:12px!important;}
.st-key-sc_menu [data-testid="stButton"] button {width:100%!important;padding:0!important;justify-content:center!important;}
.st-key-sc_menu button::before {left:50%;transform:translate(-50%,-50%);width:22px;height:22px;}
.st-key-sc_menu button [data-testid="stMarkdownContainer"] {position:absolute!important;width:1px!important;height:1px!important;overflow:hidden!important;clip-path:inset(50%)!important;white-space:nowrap!important;}
'''
    else:
        css += '''
.st-key-sc_menu .st-key-nav_alternar {position:absolute!important;top:5px;right:0;width:34px!important;max-width:34px!important;z-index:2;}
.st-key-sc_menu .st-key-nav_alternar [data-testid="stButton"] button {width:34px!important;height:34px!important;min-height:34px!important;max-height:34px!important;padding:0!important;}
'''
    return css + '</style>'


def _botao_pagina(pagina):
    st.button(PAGINAS[pagina], key=f'nav_{pagina}', help=PAGINAS[pagina],
              type='primary' if pagina == st.session_state.pagina else 'secondary',
              use_container_width=True, on_click=navegar, args=(pagina,))


def lateral():
    st.session_state.setdefault('pagina', 'inicio')
    if st.session_state.pagina not in PAGINAS:
        st.session_state.pagina = 'inicio'
    compacta = st.session_state.setdefault('barra_compacta', False)
    st.html(CSS + estilo_barra(compacta))
    # Não usamos st.sidebar: a barra não pode ser fechada pelo controle nativo.
    with st.container(key='sc_menu'):
        with st.container(key='sc_nav_header'):
            if not compacta:
                st.markdown('''<div class="sc-brand"><svg viewBox="0 0 36 36" fill="none" aria-hidden="true"><rect width="36" height="36" rx="8" fill="#28664e"/><path d="M7 28V16h8v12m0 0V9h9v19m0 0V19h5v9M5 28h26M18 13h3m-3 4h3m-3 4h3" stroke="#fff" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>SmartCity</div>''', unsafe_allow_html=True)
            acao = 'Expandir navegação' if compacta else 'Recolher navegação'
            st.button(acao, key='nav_alternar', help=acao,
                      use_container_width=True, on_click=alternar_barra)
        paginas = list(PAGINAS)
        with st.container(key='sc_servicos'):
            for p in paginas[:5]:
                _botao_pagina(p)
        with st.container(key='sc_tecnico'):
            st.markdown('<div class="sc-nav-separador"></div>', unsafe_allow_html=True)
            for p in paginas[5:]:
                _botao_pagina(p)
    return st.session_state.pagina


def cabecalho(titulo, descricao, tecnico=None):
    if st.session_state.pagina != 'inicio' or st.session_state.get('historico_paginas'):
        st.button('Voltar', key='voltar_pagina', icon=':material/arrow_back:', on_click=voltar)
    st.title(titulo, anchor=False)
    if tecnico:
        st.caption(tecnico)
    st.markdown(f'<p class="sc-intro">{html.escape(descricao)}</p>', unsafe_allow_html=True)


def rodape():
    nomes = 'Integrantes: ' + ' · '.join(html.escape(n) for n in INTEGRANTES)
    st.markdown(f'<footer class="sc-footer"><strong>SmartCity · Uma cidade melhor para todos</strong><br>Grupo 3 · Tema 4 — Smart City · Deep Learning e Machine Learning · UNI-CET<br>{nomes}<br>2026 · Projeto acadêmico com dados demonstrativos. Não é um serviço oficial da prefeitura.</footer>', unsafe_allow_html=True)


def grafico(chart):
    chart = chart.configure_view(stroke=None).configure_axis(labelColor='#52665b', titleColor='#52665b', gridColor='#e5ebe3', labelFontSize=11, titleFontSize=12).configure_legend(labelColor='#52665b', titleColor='#52665b')
    st.altair_chart(chart, use_container_width=True)


def barras(df, categoria, valor, cores=None, ordem=None, horizontal=False):
    if df.empty:
        st.info('Sem dados para esta seleção.')
        return
    cor = alt.Color(f'{categoria}:N', scale=alt.Scale(domain=list(cores),range=list(cores.values())),legend=None) if cores else alt.value(VERDE)
    cat = alt.Y(f'{categoria}:N',sort=ordem, title=None) if horizontal else alt.X(f'{categoria}:N',sort=ordem,title=None,axis=alt.Axis(labelAngle=0))
    val = alt.X(f'{valor}:Q',title=None,scale=alt.Scale(zero=True)) if horizontal else alt.Y(f'{valor}:Q',title=None,scale=alt.Scale(zero=True))
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=4, size=24 if horizontal else 34).encode(x=val if horizontal else cat,y=cat if horizontal else val,color=cor,tooltip=[categoria,alt.Tooltip(f'{valor}:Q',format='.2f' if '%' in valor else ',.0f')]).properties(height=220)
    grafico(chart)


def probabilidades(classes, p):
    df = pd.DataFrame({'Categoria':classes,'Confiança (%)':[float(v)*100 for v in p]})
    barras(df,'Categoria','Confiança (%)',ordem=df.sort_values('Confiança (%)',ascending=False).Categoria.tolist(),horizontal=True)
    st.caption('Saídas do modelo não calibradas; não representam garantia de acerto.')


def erro(exc, etapa):
    st.warning('Não foi possível concluir a análise. Verifique se o modelo está treinado e tente novamente.')
    with st.expander('Detalhes técnicos e comando de treinamento'):
        st.write(str(exc))
        st.code(f'python -m treino.treinar {etapa} --epocas 10',language='bash')
