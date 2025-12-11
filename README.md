📌 Análise de Sentimentos em Reviews do IMDB com TensorFlow

Este projeto implementa um modelo de análise de sentimentos utilizando o famoso dataset IMDB, que contém 50.000 avaliações de filmes classificadas como positivas ou negativas.
O objetivo é treinar uma rede neural simples capaz de identificar automaticamente o sentimento presente em novas reviews.

🚀 Tecnologias Utilizadas
Python

TensorFlow / Keras

Matplotlib

Deep Translator

Dataset IMDB (Keras)

Essas ferramentas permitem desde o carregamento e pré-processamento dos dados, até a construção do modelo, treino e visualização dos resultados.

🧠 Descrição do Modelo

O projeto utiliza uma arquitetura neural simples composta por:

Camada Embedding, para transformar palavras em vetores densos

GlobalAveragePooling, para reduzir a sequência a uma representação fixa

Camadas Dense, incluindo uma final com ativação sigmoid

Classificação binária: 0 = negativa, 1 = positiva

Essa abordagem resulta em um modelo leve, rápido para treinar e com desempenho sólido para tarefas básicas de PLN.

🌍 Tradução de Reviews

O projeto também inclui um módulo que seleciona reviews aleatórias do dataset, reconstrói o texto original e realiza a tradução automática para português brasileiro usando o Deep Translator — facilitando a interpretação dos resultados.