import importlib.util
import sys
from pathlib import Path
from types import ModuleType


class Estado(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class InterfaceSimulada:
    def __init__(self):
        self.session_state = Estado()
        self.botoes = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def container(self, **kwargs):
        return self

    def html(self, conteudo):
        self.css = conteudo

    def markdown(self, *args, **kwargs):
        pass

    def button(self, label, **kwargs):
        self.botoes[kwargs['key']] = kwargs


def carregar_visual(monkeypatch):
    monkeypatch.setitem(sys.modules, 'streamlit', ModuleType('streamlit'))
    monkeypatch.setitem(sys.modules, 'altair', ModuleType('altair'))
    caminho = Path(__file__).resolve().parents[1] / 'interface' / 'visual.py'
    spec = importlib.util.spec_from_file_location('visual_teste', caminho)
    visual = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(visual)
    visual.st = InterfaceSimulada()
    return visual


def test_navegacao_e_retorno(monkeypatch):
    visual = carregar_visual(monkeypatch)
    assert visual.lateral() == 'inicio'
    for pagina in visual.PAGINAS:
        botao = visual.st.botoes[f'nav_{pagina}']
        botao['on_click'](*botao['args'])
        assert visual.lateral() == pagina
    visual.voltar()
    assert visual.st.session_state.pagina == 'avaliacao'


def test_barra_compacta_preserva_paginas(monkeypatch):
    visual = carregar_visual(monkeypatch)
    visual.lateral()
    assert '--sc-nav-width:240px' in visual.st.css
    visual.st.botoes['nav_alternar']['on_click']()
    visual.st.botoes.clear()
    visual.lateral()
    assert '--sc-nav-width:68px' in visual.st.css
    assert len(visual.st.botoes) == 9
    assert 'nav_alternar' in visual.st.botoes
    assert '[data-testid="stMain"] {position' not in visual.st.css
