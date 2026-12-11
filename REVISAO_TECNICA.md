# SmartCity — revisão técnica

Versão completa baseada no SmartCity revisado, preservando o layout, a navegação e os pesos anteriores.

## Alterações
- Urgência: regras auxiliares, alertas na Ouvidoria, registro na sessão e avaliação didática transparente.
- Atenção: visualização real dos pesos médios entre cabeças do Transformer, com padding removido; mantém a oclusão de palavras.
- Imagens: preparação de sete classes RealWaste; origem, amostragem, hashes e divisão registrados. Não inclui dataset ou pesos de imagem.
- Aumento: recorte, espelhamento, rotação e fundo de borda sintético, apenas no treino. As CNNs nos dois frameworks recebem os mesmos exemplos.
- Reprodutibilidade: treino isolado em pasta temporária, validação de épocas e assinatura de imagens, tolerância de ±1 p.p. em acurácia e F1 macro. Gerador de gráficos aceita os formatos antigos/novos de JSON.
- Dependências: `python -m treino.ambiente --fixar` registra as versões realmente instaladas, sem modificar bibliotecas.
- Licenças e fontes: `dados/README.md` registra origem e ressalvas de uso dos datasets e pesos.

## Validação neste ambiente de geração
- 20 testes aprovados, 1 ignorado (TensorFlow ausente).
- Sintaxe Python conferida; importação e inferência de atenção com o peso real do Transformer verificadas.
- Preparação da base e manifesto testados com ZIP de imagens artificiais, sem uso dessas imagens para treinamento ou métricas do projeto.
- Reprodução de fundamentos e texto executada: ambas as etapas aprovadas, diferença de acurácia e F1 macro dentro de 0,01. Resultados em `experimentos/reproducao_fundamentos.json` e `experimentos/reproducao_texto.json`.
- Gerador de gráficos executado, incluindo teste de compatibilidade de JSONs de reprodução.
- Não executados nesta revisão: download integral da base, treinamento de imagem/ResNet, teste TensorFlow e interface Streamlit no navegador. Nenhuma métrica de imagem criada artificialmente.

## Primeira execução (venv já existente)
```
python -m treino.ambiente --fixar
python -m pytest -v
python -m streamlit run app.py
```
Depois, com Streamlit encerrado:
```
python dados/baixar_residuos.py
python -m treino.treinar visao --epocas 10
python -m treino.treinar transferencia --epocas 10
python -m treino.gerar_graficos
```
