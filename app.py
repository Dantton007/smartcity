import streamlit as st
from interface.visual import lateral, rodape
from interface import cidadao, tecnico

st.set_page_config(page_title='SmartCity | Cuidado com a cidade', page_icon=':material/location_city:', layout='wide', initial_sidebar_state='collapsed')

paginas = {
    'inicio': cidadao.inicio,
    'residuos': cidadao.residuos,
    'ouvidoria': cidadao.ouvidoria,
    'coleta': cidadao.coleta,
    'grupos': cidadao.grupos,
    'experimentos': tecnico.experimentos,
    'avaliacao': tecnico.avaliacao,
    'etica': tecnico.etica,
}

pagina = lateral()
with st.container(key='sc_conteudo'):
    paginas.get(pagina, cidadao.inicio)()
    rodape()
