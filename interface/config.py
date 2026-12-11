from dominio.dados import BAIRROS

ZONAS = dict(zip(BAIRROS, ['#397CA3', '#39845C', '#B77A32', '#8063A5', '#AD5948']))
VERDE = '#28664E'
AZUL = '#397CA3'
DIAS = ['Segunda-feira', 'Terça-feira', 'Quarta-feira', 'Quinta-feira', 'Sexta-feira', 'Sábado', 'Domingo']
INTEGRANTES = ['Carlos Eduardo', 'Clayton Pires', 'Dantton Pedrosa', 'Enzo de Castro', 'Isaías Neto']
NOMES = {
    'cnn_tf': 'Modelo próprio (CNN — TensorFlow)',
    'cnn_torch': 'Modelo próprio (CNN — PyTorch)',
    'cnn_sem_aumento': 'Modelo próprio sem aumento (CNN — TensorFlow)',
    'mlp_imagem': 'Rede multicamadas para imagens (MLP)',
    'resnet_zero': 'Aprendizado do zero (ResNet-18)',
    'resnet_congelado': 'Conhecimento reaproveitado (ResNet-18 congelada)',
    'resnet_parcial': 'Aprendizado adaptado (ResNet-18 — Fine-tuning)',
    'perceptron': 'Aprendizado simples (Perceptron)',
    'relu': 'Rede multicamadas (MLP — ReLU)',
    'sigmoide': 'Rede multicamadas (MLP — Sigmoide)',
    'tanh': 'Rede multicamadas (MLP — Tanh)',
    'leaky_relu': 'Rede multicamadas (MLP — Leaky ReLU)',
    'rnn': 'Rede recorrente simples (RNN)',
    'lstm': 'Rede recorrente com memória (LSTM)',
    'transformer': 'Rede baseada em atenção (Transformer)',
    'auto': 'Análise automática',
}
IMAGEM = ['cnn_tf', 'cnn_torch', 'resnet_zero', 'resnet_congelado', 'resnet_parcial']
TEXTO = ['lstm', 'transformer', 'rnn']
COLETA = ['relu', 'sigmoide', 'tanh', 'leaky_relu', 'perceptron']
PAGINAS = {'inicio': 'Início', 'residuos': 'Descarte consciente', 'ouvidoria': 'Ouvidoria cidadã', 'coleta': 'Coleta urbana', 'grupos': 'Problemas parecidos', 'experimentos': 'Experimentos', 'avaliacao': 'Avaliação dos modelos', 'etica': 'Transparência'}
MATERIAIS = {
    'paper': ('Papel', '#2766BF', 'Azul', 'Mantenha limpo e seco. Separe papéis engordurados.'),
    'cardboard': ('Papelão', '#2766BF', 'Azul', 'Dobre as caixas e mantenha o papelão seco.'),
    'plastic': ('Plástico', '#C83D36', 'Vermelho', 'Esvazie a embalagem e remova resíduos de alimentos.'),
    'glass': ('Vidro', '#318252', 'Verde', 'Proteja cacos em recipiente resistente e siga a orientação local.'),
    'metal': ('Metal', '#A77D14', 'Amarelo', 'Esvazie latas e separe materiais cortantes com cuidado.'),
    'organic': ('Orgânico', '#885C40', 'Marrom', 'Use compostagem ou coleta de orgânicos quando disponível.'),
    'trash': ('Rejeitos', '#697278', 'Cinza', 'Verifique se o item pode ser recuperado antes da coleta comum.'),
}

def nome_modelo(chave):
    return NOMES.get(chave.removeprefix('coleta_'), chave.replace('_', ' ').capitalize())

def material(chave):
    chave = str(chave).lower()
    for k, v in MATERIAIS.items():
        if chave in (k, v[0].lower()):
            return v
    return (chave.capitalize(), '#697278', 'Consulte a coleta local', 'Confira as orientações de descarte do município.')
