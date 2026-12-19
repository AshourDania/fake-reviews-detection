"""Word2Vec embeddings + deep learning models (RNN, BiLSTM, CNN), as in the original project.

Fix vs. the 2024 notebook: labels are encoded as 0/1 (not -1/1), so binary
cross-entropy is well defined (the old logs showed negative losses).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import tensorflow as tf
from gensim.models import Word2Vec
from tensorflow import keras
from tensorflow.keras import layers

import evaluate

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
MAX_LEN = 150
EMB_DIM = 100
SEED = 42
tf.keras.utils.set_random_seed(SEED)


def to_ids(texts, vocab):
    out = np.zeros((len(texts), MAX_LEN), dtype="int32")
    for i, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in t.split()][:MAX_LEN]
        out[i, : len(ids)] = ids
    return out


def build(kind: str, emb_matrix: np.ndarray) -> keras.Model:
    inp = keras.Input(shape=(MAX_LEN,), dtype="int32")
    emb_layer = layers.Embedding(emb_matrix.shape[0], EMB_DIM, mask_zero=(kind != "cnn"), name="w2v_embedding")
    x = emb_layer(inp)
    if kind == "rnn":
        x = layers.SimpleRNN(128)(x)
    elif kind == "bilstm":
        x = layers.Bidirectional(layers.LSTM(64))(x)
        x = layers.Dense(64, activation="relu")(x)
    elif kind == "cnn":
        x = layers.Conv1D(128, 5, activation="relu")(x)
        x = layers.GlobalMaxPooling1D()(x)
        x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out, name=kind)
    emb_layer.set_weights([emb_matrix])  # initialise with Word2Vec vectors (fine-tuned during training)
    model.compile(loss="binary_crossentropy", optimizer=keras.optimizers.Adam(1e-3), metrics=["accuracy"])
    return model


def main(kinds):
    df = pd.read_parquet(ROOT / "data" / "processed.parquet")
    col = "lemmatized_review"
    tr, va, te = (df[df.split == s] for s in ["train", "val", "test"])

    w2v_path = MODELS / "word2vec.model"
    if w2v_path.exists():
        w2v = Word2Vec.load(str(w2v_path))
    else:
        sents = [t.split() for t in tr[col]]
        w2v = Word2Vec(vector_size=EMB_DIM, window=10, min_count=2, workers=4, seed=SEED)
        w2v.build_vocab(sents)
        w2v.train(sents, total_examples=w2v.corpus_count, epochs=10)
        w2v.save(str(w2v_path))
        sims = {
            "most_similar_bad": [(w, round(float(s), 3)) for w, s in w2v.wv.most_similar("bad", topn=8)],
            "similarity_cheap_inexpensive": round(float(w2v.wv.similarity("cheap", "inexpensive")), 3),
            "similarity_great_awesome": round(float(w2v.wv.similarity("great", "awesome")), 3),
        }
        (ROOT / "reports" / "word2vec_examples.json").write_text(json.dumps(sims, indent=2))
        print(sims)

    # index 0 = padding, 1 = OOV
    vocab = {w: i + 2 for i, w in enumerate(w2v.wv.index_to_key)}
    emb = np.zeros((len(vocab) + 2, EMB_DIM), dtype="float32")
    emb[1] = np.random.default_rng(SEED).normal(0, 0.1, EMB_DIM)
    for w, i in vocab.items():
        emb[i] = w2v.wv[w]
    (MODELS / "vocab.json").write_text(json.dumps({"max_len": MAX_LEN, "vocab": vocab}))

    Xtr, Xva, Xte = (to_ids(d[col].tolist(), vocab) for d in (tr, va, te))
    ytr, yva, yte = (d.target.values for d in (tr, va, te))

    titles = {"rnn": "Word2Vec + RNN", "bilstm": "Word2Vec + BiLSTM", "cnn": "Word2Vec + CNN"}
    for kind in kinds:
        model = build(kind, emb)
        hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=10, batch_size=64, verbose=2,
                         callbacks=[keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=2,
                                                                  restore_best_weights=True)])
        prob = model.predict(Xte, batch_size=256, verbose=0).ravel()
        pred = (prob >= 0.5).astype(int)
        m = evaluate.compute(yte, pred, prob)
        print(titles[kind], m, flush=True)
        evaluate.save(kind, m, {"family": "deep", "display_name": titles[kind], "text_column": col,
                                "epochs_trained": len(hist.history["loss"])})
        evaluate.plot_confusion(yte, pred, kind, titles[kind])
        model.save(MODELS / f"{kind}.keras", include_optimizer=False)
        (ROOT / "reports" / f"history_{kind}.json").write_text(json.dumps(
            {k: [round(float(v), 4) for v in vs] for k, vs in hist.history.items()}))


if __name__ == "__main__":
    main(sys.argv[1:] or ["cnn", "bilstm", "rnn"])
