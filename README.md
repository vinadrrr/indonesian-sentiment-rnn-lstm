# Sentiment Analysis of Indonesian Reviews with RNN and LSTM

**Author:** Kristoforus Vinan Adriska (2802411664)
Deep Learning – GSLC 2

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vinadrrr/indonesian-sentiment-rnn-lstm/blob/main/notebook/sentiment_rnn_lstm.ipynb)

## Table of Contents

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [References](#references)

---

## 1. Introduction

This project applies Recurrent Neural Networks to a real text classification problem: deciding whether an Indonesian review is **positive**, **neutral**, or **negative**.

Two models are built and compared on the same data:

- **SimpleRNN**, the basic recurrent network
- **LSTM** (Long Short-Term Memory), a recurrent network with gates that help it remember information over longer sequences

The goal is to show how an RNN and an LSTM process a sequence of words, and to check whether the LSTM handles the longer reviews better, as expected from the vanishing gradient problem of the SimpleRNN.

The whole project runs in Google Colab and uses TensorFlow/Keras.

## 2. Case Description

Indonesian businesses such as restaurants, online shops, hotels, and app developers receive a large number of reviews every day. Reading every review manually is slow, so an automatic sentiment classifier can help them:

- monitor customer satisfaction,
- find negative reviews quickly so they can respond,
- summarize opinions about a product or service.

**Why this is a sequential data problem.** The meaning of a review depends on the order of its words. Compare:

| Review | Meaning |
|---|---|
| *makanannya enak* (the food is good) | positive |
| *makanannya tidak enak* (the food is not good) | negative |

The two sentences differ by one word, and the word *tidak* changes the meaning of the word after it. A model that treats a review as an unordered bag of words has difficulty with this. An RNN reads the review one word at a time and keeps a hidden state that carries the context of the previous words:

$$h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b_h)$$

**Task definition**

- **Input:** a review as a sequence of words (padded or truncated to 100 words)
- **Output:** one of three classes: negative, neutral, positive
- **Type:** many-to-one sequence classification

## 3. Data Description

The dataset is **SmSA (Sentiment Analysis on Indonesian Text)** from the IndoNLU benchmark (Wilie et al., 2020). It contains Indonesian reviews and comments collected from several online platforms, labeled as positive, neutral, or negative.

- Source: [IndoNLP/indonlu – smsa_doc-sentiment-prosa](https://github.com/IndoNLP/indonlu/tree/master/dataset/smsa_doc-sentiment-prosa)
- Format: TSV file with two columns, `text` and `label`, without a header
- The notebook downloads the files directly from GitHub

### Size and label distribution

| Split | Positive | Negative | Neutral | Total |
|---|---|---|---|---|
| Train | 6,416 | 3,436 | 1,148 | 11,000 |
| Validation | 735 | 394 | 131 | 1,260 |
| Test | 208 | 204 | 88 | 500 |

![Label distribution](images/label_distribution.png)

The data is **imbalanced**. Neutral reviews are only about 10% of the training set. Because of this, the models are evaluated with the **macro F1-score** as well as accuracy, and **class weights** are used during training (negative 1.067, neutral 3.194, positive 0.571).

The test set also has a different distribution from the training set. It has almost the same number of positive and negative reviews, and its reviews are shorter on average.

### Review length

| Split | Mean words | Median | Max |
|---|---|---|---|
| Train | 32.9 | 28 | 110 |
| Validation | 32.5 | 28 | 100 |
| Test | 24.9 | 22 | 90 |

![Review length](images/review_length.png)

Almost all reviews have 100 words or fewer, so the sequence length is set to **100**.

### Example data

| Text | Label |
|---|---|
| warung ini dimiliki oleh pengusaha pabrik tahu yang sudah puluhan tahun terkenal membuat tahu putih di bandung . tahu berkualitas , dipadu keahlian memasak ... | positive |
| mohon ulama lurus dan k212 mmbri hujjah partai apa yang harus diwlh agar suara islam tidak pecah-pecah | neutral |
| duh . jadi mahasiswa jangan sombong dong . kasih kartu kuning segala . belajar dulu yang baik ... | negative |

The text is informal and contains slang and typos (for example *mmbri* for *memberi*), which is common in online reviews and comments.

### Preprocessing

1. Convert the text to lowercase and remove characters other than letters and numbers.
2. Build a vocabulary of the 15,000 most frequent words from the training set using `TextVectorization`.
3. Convert each review into a sequence of word indices and pad or truncate it to 100 tokens. Index 0 is the padding.
4. Encode the labels as negative = 0, neutral = 1, positive = 2.

## 4. Performance Analysis

### Training setup

| Setting | Value |
|---|---|
| Loss function | Sparse categorical cross-entropy |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | 64 |
| Maximum epochs | 20 |
| Early stopping | monitor `val_loss`, patience 3, restore best weights |
| Class weights | balanced |

### Training curves

![Training curves](images/training_curves.png)

Both models learn quickly. Training accuracy goes above 0.95 within a few epochs, but the validation loss reaches its lowest point after only 2 to 3 epochs and then starts to increase. This is a sign of **overfitting**: the models start to memorize the training reviews instead of learning general patterns. Early stopping handles this by stopping the training and restoring the weights from the epoch with the lowest validation loss.

### Test results

| Model | Accuracy | Macro F1 |
|---|---|---|
| SimpleRNN | 0.702 | 0.6664 |
| **LSTM** | **0.758** | **0.7205** |

The LSTM is better on both metrics. Its accuracy is 5.6 percentage points higher, and its macro F1 is 5.4 points higher.

Per-class results of the SimpleRNN:

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Negative | 0.6405 | 0.9608 | 0.7686 | 204 |
| Neutral | 0.6567 | 0.5000 | 0.5677 | 88 |
| Positive | 0.8740 | 0.5337 | 0.6627 | 208 |

The SimpleRNN predicts too many reviews as negative. It finds almost all negative reviews (recall 0.96), but it labels 78 of the 208 positive reviews as negative, so its positive recall is only 0.53.

Per-class results of the LSTM:

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Negative | 0.7553 | 0.8775 | 0.8118 | 204 |
| Neutral | 0.6818 | 0.5114 | 0.5844 | 88 |
| Positive | 0.7868 | 0.7452 | 0.7654 | 208 |

![Confusion matrix](images/confusion_matrix.png)

### Analysis

1. **LSTM vs SimpleRNN.** The average training review has about 33 words. When the SimpleRNN is trained, the gradient has to pass through many time steps, and it gets smaller at each step (the vanishing gradient problem). As a result, the SimpleRNN has difficulty learning from words that appear early in a long review. The LSTM keeps information in its cell state, which is updated by addition and controlled by the forget, input, and output gates, so the gradient can flow back to the earlier words. This explains the higher score of the LSTM. The biggest improvement is on positive reviews: positive recall goes up from 0.53 to 0.75, and the number of positive reviews predicted as negative drops from 78 to 40.

2. **The neutral class is the hardest.** The LSTM has an F1-score of only 0.58 for neutral reviews and recalls about half of them. The main reason is that the neutral class has the fewest training examples, so the model sees far fewer neutral patterns. Neutral texts also do not have strong sentiment words, and some of them contain words that usually appear in positive or negative reviews, so they are easily confused with the other two classes.

3. **Negative reviews are recognized best.** Negative recall is 0.88. Negative reviews usually contain strong words such as *kecewa* (disappointed), *kotor* (dirty), or *rusak* (broken), which are easy for the model to learn.

4. **Gap between validation and test.** Validation accuracy is about 0.86, but test accuracy is about 0.76. The test set has a different label distribution and shorter reviews than the training set, so the model sees data that is somewhat different from what it was trained on.

5. **Negation is still a weakness.** On hand-written sentences, both models classified clear examples correctly, such as *"makanannya enak dan pelayanannya ramah sekali"* (positive) and *"saya kecewa, barang yang datang rusak ..."* (negative). The LSTM still made mistakes, for example classifying *"aplikasinya tidak bagus, sering error"* as positive. With only about 11,000 training reviews, the model has not fully learned how *tidak* changes the meaning of the next word.

### Possible improvements

- Use a **Bidirectional LSTM** so the model reads the review in both directions.
- Use **pretrained word embeddings** such as fastText for Indonesian instead of training the embedding from scratch.
- Add stronger **regularization**, for example recurrent dropout or a smaller embedding, to reduce overfitting.
- Use a pretrained transformer such as **IndoBERT**, which reports much higher scores on SmSA.

## 5. Coding

### Project structure

```
indonesian-sentiment-rnn-lstm/
├── README.md
├── requirements.txt
├── notebook/
│   └── sentiment_rnn_lstm.ipynb
└── images/
    ├── label_distribution.png
    ├── review_length.png
    ├── training_curves.png
    └── confusion_matrix.png
```

### How to run

1. Click the **Open in Colab** badge at the top of this page, or upload `notebook/sentiment_rnn_lstm.ipynb` to [Google Colab](https://colab.research.google.com).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Select **Runtime → Run all**.

No upload is needed because the dataset is downloaded from GitHub. To run it locally, install the libraries with `pip install -r requirements.txt`.

### Model architecture

Both models use the same structure. Only the recurrent layer is different.

```
Input (100 tokens)
→ Embedding (15,000 words → 128 dimensions, mask_zero=True)
→ SimpleRNN(64)  or  LSTM(64)
→ Dropout (0.3)
→ Dense (3, softmax)
```

| Model | Recurrent layer parameters | Total parameters |
|---|---|---|
| SimpleRNN | 12,352 | 1,932,547 |
| LSTM | 49,408 | 1,969,603 |

The LSTM layer has four times as many parameters as the SimpleRNN layer because it has four sets of weights: the forget gate, input gate, candidate cell state, and output gate.

### Main code

**Loading the data**

```python
BASE_URL = "https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/smsa_doc-sentiment-prosa/"

def load_split(name):
    return pd.read_csv(BASE_URL + name, sep="\t", header=None, names=["text", "label"])

train_df = load_split("train_preprocess.tsv")
valid_df = load_split("valid_preprocess.tsv")
test_df  = load_split("test_preprocess.tsv")
```

**Cleaning and vectorizing the text**

```python
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

vectorizer = layers.TextVectorization(
    max_tokens=15000, output_mode="int", output_sequence_length=100, standardize=None
)
vectorizer.adapt(train_df.clean.values)
X_train = vectorizer(train_df.clean.values).numpy()
```

**Building the model**

```python
def build_model(rnn_type):
    rnn_layer = layers.SimpleRNN(64) if rnn_type == "rnn" else layers.LSTM(64)
    model = keras.Sequential([
        keras.Input(shape=(MAX_LEN,)),
        layers.Embedding(VOCAB_SIZE, 128, mask_zero=True),
        rnn_layer,
        layers.Dropout(0.3),
        layers.Dense(3, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
```

`mask_zero=True` makes the recurrent layer skip the padding tokens. Without it, the zeros added at the end of short reviews would overwrite the hidden state.

**Training**

```python
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_data=(X_valid, y_valid),
    epochs=20,
    batch_size=64,
    class_weight=class_weight,
    callbacks=[early_stop],
)
```

**Predicting new reviews**

```python
def predict_sentiment(sentences, model):
    X = vectorizer(np.array([clean_text(s) for s in sentences])).numpy()
    probs = model.predict(X, verbose=0)
    return [(LABELS[p.argmax()], round(float(p.max()), 3)) for p in probs]

predict_sentiment(["makanannya enak dan pelayanannya ramah sekali"], lstm_model)
# [('positive', 0.895)]
```

The full code, including the data exploration and evaluation, is in [`notebook/sentiment_rnn_lstm.ipynb`](notebook/sentiment_rnn_lstm.ipynb).

## References

- Wilie, B., Vincentio, K., Winata, G. I., Cahyawijaya, S., Li, X., Lim, Z. Y., Soleman, S., Mahendra, R., Fung, P., Bahar, S., & Purwarianti, A. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*. Proceedings of AACL-IJCNLP 2020. https://github.com/IndoNLP/indonlu
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation, 9*(8), 1735–1780.
- TensorFlow Keras documentation: https://www.tensorflow.org/api_docs/python/tf/keras
