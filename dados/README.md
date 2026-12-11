# Dados e fontes

## Dados tabulares e texto
- Coleta: 1.500 registros sintéticos gerados em `dominio/dados.py`, com população, dia, evento e região. Rótulo alto/baixo definido por regra fictícia com ruído. Não representa dados da prefeitura.
- Ouvidoria: frases sintéticas em português, cinco secretarias, região e estilo de escrita. Duplicatas textuais exatas removidas. Templates semelhantes podem ocorrer em treino e teste; o desempenho pode cair em textos inéditos. Não há dados pessoais reais.
- Urgência: regras de linguagem em `dominio/urgencia.py`, com exemplos didáticos de acertos e falhas. Não é modelo treinado, detector validado para emergências nem canal de atendimento.
- Divisão estratificada 70/15/15, semente 42. Vocabulário e normalização tabular ajustados apenas no treino.

## Imagens — RealWaste
Single, S.; Iranmanesh, S.; Raad, R. (2023). *RealWaste*. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5SS4G. Artigo: https://doi.org/10.3390/info14120633.
- Fonte: https://archive.ics.uci.edu/dataset/908/realwaste
- Repositório dos autores: https://github.com/sam-single/realwaste
- UCI declara CC BY 4.0; o repositório dos autores declara CC BY-NC-SA 4.0. Por precaução, restringimos o uso ao projeto acadêmico não comercial, com atribuição, sem redistribuir fotos e sem afirmar autorização comercial. Confirmar os termos com os autores antes de outro uso ou redistribuição.
- Seleção de sete classes: `cardboard` (papelão), `glass` (vidro), `metal`, `organic` (Food Organics e Vegetation), `paper` (papel), `plastic` (plástico), `trash` (Miscellaneous Trash). Textile Trash é excluída. O papelão é mantido separado para análise da confusão papel × papelão. Não se transforma papelão em orgânico.
- Por padrão, até 350 imagens por classe, com amostragem aleatória fixa (42) para limitar custo; `--limite 0` seleciona todas as elegíveis. O arquivo original é temporário (~657 MB); as cópias locais são redimensionadas para 128 × 128. O manifesto `origem.json` registra fonte, seleção e hashes dos arquivos originais. O treino usa 64 × 64 e, na ResNet, redimensiona a 128 × 128.
- Duplicatas exatas por pixels de entrada são excluídas antes da divisão; duplicatas perceptuais ainda são possíveis. O manifesto `experimentos/divisao_imagens.json` registra os arquivos, hashes, classes e divisão fixa; as três estratégias ResNet usam a mesma base e divisão. Não misturar fontes ou mudar o limite entre experimentos.
- Aumento apenas no treino: uma cópia transformada de cada imagem, com recorte, espelhamento, rotação, redução e preenchimento de bordas/fundo sintético. Não é segmentação nem substituição integral do fundo. CNNs TensorFlow e PyTorch recebem exatamente o mesmo conjunto aumentado. O aumento dobra o número de exemplos por época; a comparação de tempos deve considerar esse fato.
- TrashNet (Gary Thung e Mindy Yang, https://github.com/garythung/trashnet) foi a base inicialmente prevista, mas não tem orgânicos. Não é usado para os novos treinamentos.

## Transferência de aprendizado
- ResNet-18, torchvision, `ResNet18_Weights.IMAGENET1K_V1` (`DEFAULT`), pré-treino ImageNet-1K.
- Documentação: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
- Arquitetura: He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016, https://arxiv.org/abs/1512.03385.
- Código torchvision: BSD-3-Clause, https://github.com/pytorch/vision/blob/main/LICENSE. Os pesos pré-treinados e as imagens ImageNet podem ter termos próprios; não atribuímos automaticamente a licença do código aos pesos. O script baixa os pesos oficiais localmente; não os incluímos no ZIP nem no Git. Uso acadêmico, com confirmação dos termos antes de redistribuição.

## Preparação
`python dados/baixar_residuos.py` ou `python dados/baixar_residuos.py --zip /caminho/realwaste.zip`. Não sobrescreve uma base existente. Para uma base completa, use `--limite 0` antes de treinar. As sete classes precisam estar presentes com no mínimo 20 imagens distintas cada.
