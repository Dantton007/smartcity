# SmartCity — versão integral revisada

Esta versão substitui a interface das versões anteriores, mantendo os modelos, os pesos, os resultados e as páginas da V2 original. O pacote contém a pasta SmartCity. Extraia na pasta da disciplina, ao lado de `.venv`.

## Navegação

A barra é um contêiner próprio de largura fixa, com 240 px expandida e 68 px recolhida. Os botões são widgets nativos do Streamlit, com ícones SVG e nomes acessíveis. Os serviços ficam na parte superior, com separação da marca, e os itens técnicos ficam na parte inferior. O botão de alternância nunca é removido. O conteúdo principal mantém seu fluxo nativo; apenas seu recuo lateral acompanha a barra. A navegação e o histórico permanecem em `st.session_state`.

## Execução

```bash
cd SmartCity
source ../.venv/bin/activate
find . -type f -name '*:Zone.Identifier*' -delete
python -m pytest -q
python -m streamlit run app.py
```

A venv existente é suficiente se já contém as dependências listadas. Não é necessário reinstalar os frameworks. Os integrantes estão configurados em `interface/config.py`.

## Validação e limites

A compilação e os testes automatizados do núcleo e da lógica de navegação foram executados. O layout foi conferido em Chromium com uma estrutura HTML representativa, em quatro tamanhos de tela e nos dois estados da barra. Isso não substitui o teste do Streamlit real, que não estava disponível no ambiente de geração. Confira todas as páginas na sua máquina; a aparência pode depender da versão do Streamlit. Os modelos de visão e os experimentos de transferência de aprendizado ainda requerem treinamento, conforme README. Resultados locais adicionais não estão incluídos no ZIP. Não há métricas inventadas.
