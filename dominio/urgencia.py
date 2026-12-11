import re
import unicodedata


def normalizar(texto):
    texto = unicodedata.normalize('NFKD', str(texto).lower())
    return ' '.join(re.findall(r'[a-z0-9]+', ''.join(c for c in texto if not unicodedata.combining(c))))


REGRAS = {
    'Risco elétrico': r'\b(?:fio[s]? (?:eletricos? )?(?:caidos?|expostos?|soltos?|energizados?)|cabos? (?:eletricos? )?(?:caidos?|expostos?)|choque eletrico|poste pegando fogo)\b',
    'Incêndio ou explosão': r'\b(?:incendio|pegando fogo|explosao|vazamento de gas|cheiro de gas)\b',
    'Risco à integridade física': r'\b(?:risco de vida|risco a vida|pessoa[s]? ferida[s]?|atropelamento|desabamento|risco de desabar|pessoa presa|crianca em perigo|afogamento|inconsciente|sem respirar)\b',
    'Emergência urbana': r'\b(?:alagamento com (?:pessoas|familias)|enchente com (?:pessoas|familias)|ponte prestes a cair|acidente grave)\b',
}


def detectar(texto):
    t = normalizar(texto)
    sinais = [nome for nome, regra in REGRAS.items() if re.search(regra, t)]
    return {'possivel_urgencia': bool(sinais), 'sinais': sinais,
            'metodo': 'Triagem por regras de linguagem; não é diagnóstico nem despacho oficial.'}


# Exemplos separados das regras, para documentar limites do protótipo.
EXEMPLOS = [
    ('Há fios elétricos caídos perto da escola.', 1),
    ('O vizinho relatou cheiro de gás na praça.', 1),
    ('Uma pessoa está inconsciente na calçada.', 1),
    ('Uma ponte prestes a cair bloqueia a via.', 1),
    ('O lixo não foi recolhido desde ontem.', 0),
    ('A lâmpada da rua está queimada.', 0),
    ('Gostaria de solicitar uma consulta.', 0),
    ('A faixa de pedestres precisa de pintura.', 0),
    ('Não há incêndio, apenas sujeira na praça.', 0),
    ('Tem um cabo dando faíscas perto do ponto.', 1),
]


def avaliar_exemplos():
    from avaliacao.metricas import calcular
    y = [r[1] for r in EXEMPLOS]
    p = [int(detectar(r[0])['possivel_urgencia']) for r in EXEMPLOS]
    return {'metricas': calcular(y,p,['Sem urgência','Possível urgência']),
            'exemplos': [{'texto':t,'esperado':a,'previsto':b} for (t,a),b in zip(EXEMPLOS,p)],
            'limite':'Amostra didática de 10 frases, não validação clínica ou operacional.'}
