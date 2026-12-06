"""Task 6: Character-based text generation with an LSTM.

Trains a character-level LSTM on Shakespeare's plays from the NLTK Gutenberg
corpus and generates text at three sampling temperatures.

Usage:
    python char_lstm.py                 # full run (train + generate)
    python char_lstm.py --epochs 5      # shorter run
    python char_lstm.py --generate-only # reuse the saved model
"""

import argparse
import json
import os
import time

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402
from tensorflow.keras import layers  # noqa: E402

import nltk  # noqa: E402

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
AUTHOR = "William Shakespeare"
FILE_IDS = [
    "shakespeare-caesar.txt",
    "shakespeare-hamlet.txt",
    "shakespeare-macbeth.txt",
]
SEQ_LEN = 40          # length of each input sequence (task requirement)
STEP = 3              # stride between the starts of consecutive sequences
EMBED_DIM = 64
LSTM_UNITS = 256
DROPOUT = 0.2
BATCH_SIZE = 256
LEARNING_RATE = 2e-3
VAL_FRACTION = 0.05
SEED = 42

TEMPERATURES = [0.2, 0.7, 1.2]
GEN_LENGTH = 400
OUT_DIR = "outputs"


def set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


# ----------------------------------------------------------------------------
# 1. Load the corpus
# ----------------------------------------------------------------------------
def load_corpus() -> str:
    try:
        from nltk.corpus import gutenberg
        gutenberg.fileids()
    except LookupError:
        nltk.download("gutenberg", quiet=True)
        from nltk.corpus import gutenberg

    texts = [gutenberg.raw(fid) for fid in FILE_IDS]
    # Concatenate the plays, separated by blank lines.
    return "\n\n".join(texts)


# ----------------------------------------------------------------------------
# 2-3. Character <-> index dictionaries
# ----------------------------------------------------------------------------
def build_vocab(text: str):
    chars = sorted(set(text))                                # distinct characters
    char_to_idx = {ch: i for i, ch in enumerate(chars)}      # char -> int
    idx_to_char = {i: ch for ch, i in char_to_idx.items()}   # int  -> char
    return chars, char_to_idx, idx_to_char


# ----------------------------------------------------------------------------
# 4. Overlapping training sequences (40 chars -> next char)
# ----------------------------------------------------------------------------
def make_sequences(text: str, char_to_idx: dict, seq_len: int = SEQ_LEN,
                   step: int = STEP):
    encoded = np.array([char_to_idx[c] for c in text], dtype=np.int32)
    starts = np.arange(0, len(encoded) - seq_len, step)
    # X[i] = encoded[s : s+40], y[i] = encoded[s+40]
    X = np.stack([encoded[s:s + seq_len] for s in starts])
    y = encoded[starts + seq_len]
    return X, y


# ----------------------------------------------------------------------------
# 5. Model
# ----------------------------------------------------------------------------
def build_model(vocab_size: int) -> keras.Model:
    model = keras.Sequential([
        keras.Input(shape=(SEQ_LEN,), dtype="int32"),
        layers.Embedding(vocab_size, EMBED_DIM, name="char_embedding"),
        layers.LSTM(LSTM_UNITS, return_sequences=True, name="lstm_1"),
        layers.Dropout(DROPOUT, name="dropout_1"),
        layers.LSTM(LSTM_UNITS, name="lstm_2"),
        layers.Dropout(DROPOUT, name="dropout_2"),
        layers.Dense(vocab_size, activation="softmax", name="next_char"),
    ], name="char_lstm")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE,
                                        clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ----------------------------------------------------------------------------
# 7. Sampling with temperature
# ----------------------------------------------------------------------------
def sample(preds: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    preds = np.asarray(preds, dtype=np.float64)
    logits = np.log(preds + 1e-12) / temperature
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))


_PREDICT_CACHE = {}


def _compiled_predict(model):
    """Graph-compiled single forward pass (much faster than model.predict
    when called once per generated character)."""
    key = id(model)
    if key not in _PREDICT_CACHE:
        _PREDICT_CACHE[key] = tf.function(
            lambda x: model(x, training=False),
            input_signature=[tf.TensorSpec([1, SEQ_LEN], tf.int32)])
    return _PREDICT_CACHE[key]


def generate(model, seed_text, char_to_idx, idx_to_char, temperature,
             length=GEN_LENGTH, rng_seed=SEED) -> str:
    rng = np.random.default_rng(rng_seed)
    predict = _compiled_predict(model)
    window = [char_to_idx[c] for c in seed_text[-SEQ_LEN:]]
    out = []
    for _ in range(length):
        x = np.array([window], dtype=np.int32)
        preds = predict(tf.constant(x)).numpy()[0]
        nxt = sample(preds, temperature, rng)
        out.append(idx_to_char[nxt])
        window = window[1:] + [nxt]
    return "".join(out)


class SampleCallback(keras.callbacks.Callback):
    """Print a short low-temperature sample after every few epochs."""

    def __init__(self, seed_text, c2i, i2c, every=5):
        super().__init__()
        self.seed_text, self.c2i, self.i2c, self.every = seed_text, c2i, i2c, every

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.every == 0:
            txt = generate(self.model, self.seed_text, self.c2i, self.i2c,
                           temperature=0.5, length=150)
            print(f"\n--- sample after epoch {epoch + 1} (T=0.5) ---\n"
                  f"{self.seed_text}|{txt}\n")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()

    set_seeds()
    os.makedirs(OUT_DIR, exist_ok=True)
    model_path = os.path.join(OUT_DIR, "char_lstm.keras")

    # ---- data -------------------------------------------------------------
    text = load_corpus()
    chars, char_to_idx, idx_to_char = build_vocab(text)
    vocab_size = len(chars)

    stats = {
        "author": AUTHOR,
        "files": {fid: len(nltk.corpus.gutenberg.raw(fid)) for fid in FILE_IDS},
        "total_characters": len(text),
        "unique_characters": vocab_size,
        "vocabulary": "".join(chars),
    }
    print(f"Author: {AUTHOR}")
    for fid, n in stats["files"].items():
        print(f"  {fid}: {n:,} characters")
    print(f"Total characters: {len(text):,}")
    print(f"Unique characters: {vocab_size}")
    print(f"Vocabulary: {''.join(chars)!r}")
    print("char_to_idx (first 10):",
          dict(list(char_to_idx.items())[:10]))
    print("idx_to_char (first 10):",
          dict(list(idx_to_char.items())[:10]))

    X, y = make_sequences(text, char_to_idx)
    stats["num_sequences"] = int(len(X))
    stats["seq_len"], stats["step"] = SEQ_LEN, STEP
    print(f"Sequences: {len(X):,}  X shape={X.shape}  y shape={y.shape}")
    print("Example sequence -> target:")
    for i in range(3):
        src = "".join(idx_to_char[j] for j in X[i])
        print(f"  {src!r} -> {idx_to_char[int(y[i])]!r}")

    # Hold out the *last* 5% of sequences (contiguous text, so no leakage of
    # near-identical overlapping windows between train and validation).
    n_val = int(len(X) * VAL_FRACTION)
    X_train, y_train = X[:-n_val], y[:-n_val]
    X_val, y_val = X[-n_val:], y[-n_val:]

    # Fixed seed for generation: the opening of a Hamlet scene.
    seed_start = text.find("Ham. To be, or not to be")
    seed_text = text[seed_start:seed_start + SEQ_LEN]
    stats["seed_text"] = seed_text

    # ---- model --------------------------------------------------------------
    if args.generate_only and os.path.exists(model_path):
        model = keras.models.load_model(model_path)
    else:
        model = build_model(vocab_size)
        model.summary()
        callbacks = [
            keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss",
                                            save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                              patience=2, min_lr=1e-4,
                                              verbose=1),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                          restore_best_weights=True,
                                          verbose=1),
            keras.callbacks.CSVLogger(os.path.join(OUT_DIR, "training_log.csv")),
            SampleCallback(seed_text, char_to_idx, idx_to_char, every=5),
        ]
        t0 = time.time()
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            batch_size=BATCH_SIZE,
            epochs=args.epochs,
            shuffle=True,
            callbacks=callbacks,
            verbose=2,
        )
        stats["training_seconds"] = round(time.time() - t0, 1)
        stats["epochs_run"] = len(history.history["loss"])
        best = int(np.argmin(history.history["val_loss"]))
        stats["best_epoch"] = best + 1
        stats["best_val_loss"] = float(history.history["val_loss"][best])
        stats["best_val_accuracy"] = float(history.history["val_accuracy"][best])
        stats["train_loss_at_best"] = float(history.history["loss"][best])
        stats["train_accuracy_at_best"] = float(history.history["accuracy"][best])
        model.save(model_path)

    stats["params"] = int(model.count_params())

    # ---- generation ---------------------------------------------------------
    samples = {}
    print(f"\nSeed: {seed_text!r}\n")
    for t in TEMPERATURES:
        gen = generate(model, seed_text, char_to_idx, idx_to_char, t)
        samples[str(t)] = gen
        print(f"===== temperature {t} =====\n{seed_text}{gen}\n")

    with open(os.path.join(OUT_DIR, "samples.txt"), "w") as f:
        f.write(f"Seed ({SEQ_LEN} chars): {seed_text!r}\n")
        f.write(f"Generated characters per sample: {GEN_LENGTH}\n\n")
        for t, gen in samples.items():
            f.write(f"===== temperature {t} =====\n{seed_text}{gen}\n\n")
    stats_path = os.path.join(OUT_DIR, "stats.json")
    if args.generate_only and os.path.exists(stats_path):
        # Keep the training statistics recorded by the original run.
        with open(stats_path) as f:
            stats = {**json.load(f), **stats}
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
