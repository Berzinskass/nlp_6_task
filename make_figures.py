"""Figures and sample statistics for the LaTeX report (report/figures/).

Reads the outputs of char_lstm.py (outputs/training_log.csv, outputs/samples.txt)
and the NLTK corpus; does not retrain anything.
"""

import csv
import json
import os
import re
from collections import Counter

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from nltk.corpus import gutenberg  # noqa: E402

FILE_IDS = ["shakespeare-caesar.txt", "shakespeare-hamlet.txt",
            "shakespeare-macbeth.txt"]
OUT = os.path.join("report", "figures")

# Validated categorical slots 1-2 (light mode) + neutral text/grid inks.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT,
    "axes.linewidth": 0.6,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "savefig.bbox": "tight",
})


def char_frequency(text):
    counts = Counter(text)
    total = len(text)
    top = counts.most_common(30)
    names = {" ": "\u2423", "\n": r"\n"}
    labels = [names.get(c, c) for c, _ in top]
    shares = [100 * n / total for _, n in top]

    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    ax.bar(range(len(top)), shares, width=0.7, color=BLUE, edgecolor="white",
           linewidth=0.8)
    ax.set_xticks(range(len(top)), labels, fontfamily="monospace")
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Share of characters (%)")
    ax.set_xlim(-0.6, len(top) - 0.4)
    for i in (0, 1):  # label only the two outliers
        ax.text(i, shares[i] + 0.3, f"{shares[i]:.1f}", ha="center",
                va="bottom", fontsize=7, color=TEXT)
    fig.savefig(os.path.join(OUT, "char_frequency.pdf"))
    plt.close(fig)
    return counts


def training_curves():
    with open(os.path.join("outputs", "training_log.csv")) as f:
        rows = list(csv.DictReader(f))
    ep = [int(r["epoch"]) + 1 for r in rows]
    series = {k: [float(r[k]) for r in rows]
              for k in ("loss", "val_loss", "accuracy", "val_accuracy")}
    best = ep[series["val_loss"].index(min(series["val_loss"]))]

    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4))
    for ax, (tr, va, ylab, fmt) in zip(axes, [
        ("loss", "val_loss", "Cross-entropy loss", "{:.2f}"),
        ("accuracy", "val_accuracy", "Accuracy", "{:.1%}"),
    ]):
        ax.axvline(best, color=TEXT2, linewidth=0.8, linestyle=":")
        ax.plot(ep, series[tr], color=BLUE, linewidth=1.6, label="training")
        ax.plot(ep, series[va], color=ORANGE, linewidth=1.6, linestyle="--",
                label="validation")
        ax.plot([best], [series[va][best - 1]], "o", color=ORANGE, ms=4.5,
                mec="white", mew=1.0)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylab)
        ax.set_xticks(range(2, ep[-1] + 1, 2))
        ax.set_xlim(0.5, ep[-1] + 3.6)
        # direct labels at the line ends
        for key, col, name in ((tr, BLUE, "train"), (va, ORANGE, "val")):
            ax.text(ep[-1] + 0.4, series[key][-1],
                    f"{name} {fmt.format(series[key][-1])}",
                    va="center", fontsize=7, color=TEXT)
            ax.plot([ep[-1]], [series[key][-1]], "o", color=col, ms=3)
    axes[1].yaxis.set_major_formatter(
        matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))
    axes[0].text(best + 0.3, axes[0].get_ylim()[1] * 0.97,
                 f"best epoch ({best})", fontsize=7, color=TEXT2, va="top")
    axes[0].legend(frameon=False, fontsize=7, loc="upper right",
                   bbox_to_anchor=(1.0, 0.86))
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(OUT, "training_curves.pdf"))
    plt.close(fig)


def sample_stats(text):
    vocab = {w.lower() for w in re.findall(r"[A-Za-z']+", text)}
    s = open(os.path.join("outputs", "samples.txt")).read()
    seed = json.load(open(os.path.join("outputs", "stats.json")))["seed_text"]
    parts = re.split(r"===== temperature (\S+) =====\n", s)[1:]
    stats = {}
    for t, body in zip(parts[::2], parts[1::2]):
        gen = body.strip("\n")[len(seed):]
        words = [w.lower().strip("'") for w in re.findall(r"[A-Za-z']+", gen)]
        words = [w for w in words if w]
        bigrams = Counter(zip(words, words[1:]))
        stats[t] = {
            "words": len(words),
            "valid_share": sum(w in vocab for w in words) / len(words),
            "distinct_share": len(set(words)) / len(words),
            "repeated_bigrams": sum(v - 1 for v in bigrams.values() if v > 1),
            "the_share": words.count("the") / len(words),
        }
    return stats


def main():
    os.makedirs(OUT, exist_ok=True)
    text = "\n\n".join(gutenberg.raw(f) for f in FILE_IDS)
    counts = char_frequency(text)
    training_curves()
    st = sample_stats(text)
    eda = {
        "letters_share": sum(n for c, n in counts.items() if c.isalpha()) / len(text),
        "upper_share": sum(n for c, n in counts.items() if c.isupper()) / len(text),
        "rare_chars": {c: n for c, n in counts.items() if n < 20},
        "lines": text.count("\n"),
        "per_play_words": {f: len(gutenberg.words(f)) for f in FILE_IDS},
        "sample_stats": st,
    }
    with open(os.path.join(OUT, "figure_stats.json"), "w") as f:
        json.dump(eda, f, indent=2)
    print(json.dumps(eda, indent=2))


if __name__ == "__main__":
    main()
