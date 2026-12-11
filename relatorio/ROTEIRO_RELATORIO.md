# Roteiro do relatório técnico (8 a 12 páginas)

1. Contexto, problema, objetivos e funcionalidades, incluindo painel por bairro e tema.
2. Origem dos dados, licenças, divisão e limitações; especificar as classes efetivas.
3. Fundamentos: MLP `forward` e `gradientes`, XOR e ativações. Para entropia cruzada binária com saída sigmoide, delta de saída = (p-y)/N; dW = A_anterior.T @ delta, db = soma(delta); delta oculto = (delta seguinte @ W seguinte.T) * derivada(z). O perceptron de limiar usa regra de correção discreta, não uma retropropagação diferenciável. Explicar a saturação da sigmoide/tanh e normas dos gradientes.
4. CNN: 16 e 32 filtros 3×3, pooling, GAP, densa 64, dropout 0,25, logits. Comparar parâmetros, tempo, acurácia e F1 com MLP achatada. Comparar TensorFlow e PyTorch e indicar linhas de implementação de cada arquitetura (não misturar linhas de scripts auxiliares sem esclarecer).
5. Texto: tokenização e padding, embedding 48, RNN/LSTM e Transformer com quatro cabeças, camada feed-forward 96, residual e normalização. Comparar curvas, tempo e F1.
6. ResNet-18: treino do zero, congelado e parcial (layer4 + fc). Comparar acurácia, F1, tempo, tamanho e parâmetros treináveis; incluir embeddings e PCA.
7. Avaliação: matrizes, classes confundidas, ROC binária, curvas e diagnóstico de overfitting; Grad-CAM e oclusão de palavras. Incluir erros reais e métricas de viés por bairro e estilo.
8. Model Card, ética e LGPD; estudo ENADE (300 lixeiras e 50 mil reclamações mensais). Justificar recomendação com resultados, declarar limitações sobre consumo.
9. Testes, reprodutibilidade e conclusões; registrar contribuições reais, fontes e uso de IA.

Este roteiro não é o PDF final; preencher com métricas e análises após todos os experimentos. Não inventar números, autores, contribuições ou medições.
