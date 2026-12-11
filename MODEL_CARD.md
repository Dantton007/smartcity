# Model Card — CNN de resíduos

**Finalidade:** demonstrar classificação de resíduos em uma prefeitura fictícia. Não é um sistema de decisão autônoma, nem garante a reciclabilidade real de um item. O modelo é uma CNN pequena, com duas convoluções, max pooling, global average pooling, camada densa e dropout. A saída é um vetor de logits transformado em probabilidades por softmax.

**Treino e avaliação:** dados RealWaste, conforme fonte e seleção descritas em `dados/README.md`; divisão estratificada 70/15/15, semente 42. Acurácia, F1 macro, F1 por classe e matriz de confusão são gravados após execução em `experimentos/cnn_tf.json`. Não há números de desempenho presumidos.

**Limitações:** fotos de fundo uniforme podem não representar lixeiras reais; iluminação, sujeira, objetos misturados, materiais semelhantes e classes pouco frequentes podem causar erros. RealWaste inclui orgânicos; o projeto reúne resíduos alimentares e vegetação em uma única classe e exclui resíduos têxteis. A seleção de até 350 imagens por classe não representa a distribuição real do lixo. A confiança softmax não é probabilidade calibrada. A análise Grad-CAM ajuda a investigar regiões da imagem, não prova causalidade.

**Ética:** não enviar dados pessoais reais ou imagens de pessoas. Textos do projeto são fictícios. Na ouvidoria, métricas por bairro e estilo de escrita ajudam a detectar diferenças, mas a base sintética não prova equidade no mundo real. Encaminhamentos devem passar por revisão humana; não priorizar bairros apenas pela confiança do modelo. Não aplicar sanções automáticas. Dados reais exigiriam finalidade, minimização, controle de acesso, retenção e avaliação LGPD.

**Status:** protótipo acadêmico. Completar este documento com resultados reais, erros e decisão de uso depois dos treinamentos.

**Triagem de urgência:** componente auxiliar baseado em regras textuais; expressões não previstas, negações e ironia podem levar a falsos negativos ou positivos. Nunca substitui os canais oficiais de emergência.
