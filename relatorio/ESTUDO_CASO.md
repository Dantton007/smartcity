# Estudo de caso — 300 lixeiras e 50 mil reclamações/mês

A comparação deve utilizar a CNN própria e as três estratégias ResNet-18, além de LSTM e Transformer. Para as lixeiras, medir acurácia e F1 macro, tamanho dos pesos, latência e consumo energético no processador embarcado. Tamanho e latência de CPU/GPU do notebook são apenas indicadores indiretos de custo; não medimos energia nem latência no hardware final. Uma CNN pequena pode ser candidata à implantação se a diferença de desempenho for aceitável; caso a ResNet apresente benefício relevante, avaliar compressão e o orçamento de hardware antes de adotá-la.

Na ouvidoria, comparar F1 macro, erros por secretaria, latência por reclamação e métricas por bairro e estilo. LSTM tem processamento sequencial; Transformer usa atenção e pode paralelizar posições, mas tem custo de atenção quadrático no comprimento da sequência. A escolha depende das medições reais, não apenas da arquitetura. Para 50 mil textos por mês, testar picos, capacidade de fila, latência e revisão de casos duvidosos.

O atendimento não deve favorecer bairros com linguagem formal. Monitorar diferenças de F1, encaminhamentos errados, recursos humanos para correção e transparência. Evitar o uso de dados pessoais sem necessidade. A recomendação final deve ser preenchida com os resultados medidos no projeto, sem alegar testes em lixeiras que não ocorreram.
