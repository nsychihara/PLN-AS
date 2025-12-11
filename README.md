📦 Instalação de Dependências

!pip install tensorflow matplotlib


📥 Carregando o Dataset IMDB

from tensorflow.keras.datasets import imdb

(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=10000)


🔧 Pré-processamento dos Dados

from tensorflow.keras.preprocessing.sequence import pad_sequences

x_train = pad_sequences(x_train, maxlen=256, padding='post', truncating='post')
x_test = pad_sequences(x_test, maxlen=256, padding='post', truncating='post')


🧠 Construção do Modelo

model = Sequential([
    Embedding(input_dim=10000, output_dim=16),
    GlobalAveragePooling1D(),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])


⚙️ Compilação e Treinamento

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(x_train, y_train, epochs=10, batch_size=512, validation_split=0.2)


🧪 Avaliação

test_loss, test_accuracy = model.evaluate(x_test, y_test)
print(f'Test accuracy: {test_accuracy}')


📈 Gráfico de Acurácia

plt.plot(history.history['accuracy'], label='accuracy')
plt.plot(history.history['val_accuracy'], label='val_accuracy')


🤖 Gerando Predições

predictions = model.predict(x_test[:, 20:25])
predicted_labels = [1 if prediction > 0.5 else 0 for prediction in predictions]


🔠 Reconstruindo as palavras do dataset

word_index = imdb.get_word_index()
word_index = {k: (v+3) for k, v in word_index.items()}
word_index["<PAD>"] = 0
word_index["<START>"] = 1
word_index["<UNK>"] = 2

index_word = {v: k for k, v in word_index.items()}


📝 Exibindo Reviews Decodificadas

for i in range(20, 25):
    review = ' '.join([index_word.get(int(idx), "<UNK>") for idx in x_test[i] if idx > 2])


🌍 Tradução das Reviews (Deep Translator)

pip install googletrans==4.0.0rc1
!pip install deep-translator


📌 Saída Exemplo

O script mostra:

Review em inglês

Tradução para PT-BR

Predição do modelo (Positiva / Negativa)

Classe verdadeira do dataset