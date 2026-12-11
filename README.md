# SmartCity — Grupo 3 · Tema 4

Laboratório de IA para uma prefeitura fictícia. Classifica imagens, encaminha reclamações, prevê demanda de coleta e agrupa textos semelhantes. Interface Streamlit e modelos separados.

## Executar

Na pasta do projeto, com a venv da disciplina ativada:

```bash
python -m pip show streamlit
python -m pytest -q
python -m treino.treinar fundamentos --epocas 10
python -m treino.treinar texto --epocas 10
python -m streamlit run app.py
```

`python main.py` também abre a interface. Nenhuma página inventa previsões na ausência de pesos. Os resultados e modelos dos treinamentos são armazenados em `experimentos/` e `modelos_salvos/`.

## Visão computacional

Leia `dados/README.md` para as fontes e termos de uso. A base atual é RealWaste, com sete classes incluindo orgânicos. O download temporário ocupa aproximadamente 657 MB; o subconjunto local é redimensionado e limitado a 350 imagens por classe por padrão.

```bash
python dados/baixar_residuos.py
python -m treino.treinar visao --epocas 10
python -m treino.treinar transferencia --epocas 10
python -m treino.gerar_graficos
```

Para usar um ZIP já baixado: `python dados/baixar_residuos.py --zip /caminho/realwaste.zip`. A preparação não sobrescreve uma pasta de imagens existente. A transferência baixa os pesos oficiais da ResNet-18; usar GPU, se disponível. Uma época serve apenas como teste de execução. As comparações usam a mesma divisão fixa, com manifestos e hashes. Não ajustar hiperparâmetros pelo teste.

## Ambiente e versões

Na venv de entrega, execute `python -m treino.ambiente --fixar`. O comando escreve `requirements.txt` com as versões exatas instaladas, incluindo `+cu132` ou `+cpu` quando presentes; registra também `requirements-lock.txt`, `ambiente-completo.txt` e `ambiente-python.txt`. Não instala nem desinstala bibliotecas. As faixas de dependências distribuídas inicialmente ficam em `requirements-bootstrap.txt`. Em outro hardware, use os builds compatíveis de PyTorch/Torchvision indicados em https://pytorch.org/get-started/locally/ e as faixas de bootstrap; um lock CUDA não é necessariamente instalável no índice PyPI padrão nem apropriado para CPU/Colab.

## Mapeamento

| Ementa | Módulo | Experimento |
|---|---|---|
| 3.1 | fundamentos/ e dominio/dados.py | `fundamentos` (XOR, ativações, previsão de coleta, gradientes) |
| 3.2 | modelos/cnn_tf.py, cnn_torch.py | `visao` (CNN com/sem augmentation e MLP achatada) |
| 3.3 | modelos/pipeline_texto.py, texto.py | `texto` (RNN, LSTM e Transformer) |
| 3.4 | modelos/finetuning.py, embeddings.py | `transferencia`, `texto` e `visao` (três estratégias, PCA, dois frameworks, .keras/.pt) |
| 3.5 | avaliacao/metricas.py, interpretacao.py | métricas de teste, ROC binária, Grad-CAM, atenção real do Transformer, oclusão de palavras, viés e curvas |
| Complementares | interface/cidadao.py, dominio/urgencia.py | painel por bairro e tema e triagem auxiliar de urgências por regras |

## Entrega

Ainda é necessário executar os treinamentos de imagem e verificar a interface no ambiente de entrega, revisar métricas, comparar consumo no estudo de caso (ou declarar não medido), validar reprodutibilidade ±1 ponto percentual, completar o relatório técnico de 8 a 12 páginas com resultados reais, citar licenças e declarar a divisão real de tarefas. O código foi elaborado com apoio do ChatGPT; declarar o uso de IA no relatório (estrutura, implementação, testes e documentação) e revisar todos os módulos com a equipe. Cada integrante deve contribuir de forma real no Git. Não confundir a presença dos scripts com experimentos concluídos.

O arquivo `MODEL_CARD.md` e `relatorio/ESTUDO_CASO.md` são rascunhos técnicos a finalizar com os resultados reais. Os pesos leves de coleta e texto podem ser versionados; os pesos grandes de imagem são ignorados pelo Git e os comandos acima os regeneram. Para publicar os resultados sem pesos, incluir JSONs e gráficos produzidos em `experimentos/`.

## Evidências incluídas no ZIP

Fundamentos e texto foram executados por 10 épocas solicitadas (fundamentos usa 100 épocas por ativação). Os pesos pequenos, JSONs, CSV e gráficos incluídos foram produzidos por esses scripts. O conjunto textual é sintético e simples, portanto uma pontuação alta não comprova desempenho em textos reais. Na versão anterior, os 16 testes passaram na máquina do grupo. A versão atual adiciona testes de urgência, atenção, dados e reprodutibilidade. Execute novamente na venv de entrega. Streamlit, treinamento de visão e transferência ainda precisam ser verificados na máquina de entrega. Para comparar uma segunda execução com a primeira, use `python -m treino.verificar fundamentos --epocas 10` ou substitua a etapa (o script treina em pasta temporária, preserva os pesos e resultados originais e registra a diferença em JSON). A tolerância de 1 ponto percentual precisa ser medida no ambiente de entrega, não presumida.

Para gerar tabelas e gráficos a partir dos resultados registrados: `python -m treino.gerar_graficos`.

## Interface V2

As oito páginas foram reorganizadas com navegação por botões, histórico de retorno, tema claro e nomes centralizados em `interface/config.py`. A barra revisada usa um contêiner próprio de 240/68 px, independente do recolhimento nativo do Streamlit. Veja `ATUALIZACAO_V2.md`. Os integrantes informados estão em `INTEGRANTES` nesse arquivo. A seleção automática usa a acurácia de validação da última época registrada, e não a métrica de teste. Se não houver avaliação de validação, usa o primeiro modelo disponível. Os registros adicionados e históricos permanecem na sessão, sem banco de dados. Galeria e arquivo utilizam o seletor do navegador; câmera depende de permissão e contexto seguro. Os modelos e resultados da versão anterior foram preservados; nenhuma métrica nova foi inventada. Os treinamentos de imagem continuam pendentes no ZIP original.

## Revisão técnica

A navegação e a identidade visual da última versão foram preservadas. A Ouvidoria agora alerta sobre possíveis urgências sem depender do classificador de secretaria, e o Transformer exibe uma matriz de atenção real, média entre cabeças, sem padding. As regras de urgência têm avaliação didática separada, não equivalem a um classificador neural nem excluem riscos. A página Transparência expõe seus limites. O gerador de gráficos tolera JSONs de reprodução antigos em lista; os novos resultados registram a tolerância e preservam os arquivos de treino.

Para reproduzir, depois dos treinos: `python -m treino.verificar fundamentos --epocas 10`, `python -m treino.verificar texto --epocas 10`, `python -m treino.verificar visao --epocas 10`, `python -m treino.verificar transferencia --epocas 10`. Utilize as mesmas épocas e o mesmo conjunto de imagens do treino original. A tolerância é avaliada em acurácia e F1 macro; não é garantida entre hardware/versões diferentes.

Nenhum treinamento de imagem ou de transferência foi executado na geração desta revisão. Os modelos anteriores de coleta e linguagem foram preservados. Não existem métricas novas de imagem até a execução dos scripts. O relatório técnico final e o relatório de experimentos serão completados com resultados reais.
