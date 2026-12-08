# Task 6: Character-Based Text Generation with an LSTM

All code is in [`char_lstm.py`](char_lstm.py). The outputs of the run described here are in
[`outputs/`](outputs): generated samples (`samples.txt`), corpus and training statistics (`stats.json`),
per-epoch metrics (`training_log.csv`) and the trained model (`char_lstm.keras`). The full console
log is in [`train.log`](train.log).

Stack: Python 3.13, TensorFlow/Keras 2.22 (CPU), NLTK 3.10. Random seed: 42.

---

## 1. Selected texts

**Author:** William Shakespeare. The NLTK Gutenberg corpus contains three of his tragedies, and all
three were used:

| NLTK file | Title | Year (as given in the text) | Characters | Words (NLTK tokens) |
|---|---|---|---:|---:|
| `shakespeare-caesar.txt` | *The Tragedie of Julius Caesar* | 1599 | 112,310 | 25,833 |
| `shakespeare-hamlet.txt` | *The Tragedie of Hamlet* | 1599 | 162,881 | 37,360 |
| `shakespeare-macbeth.txt` | *The Tragedie of Macbeth* | 1603 | 100,351 | 23,140 |

The three raw texts were concatenated, separated by a blank line (`"\n\n"`), into one training string.

* **Total number of characters in the training corpus: 375,546**
* **Number of unique characters: 74**

The vocabulary (sorted) is:

```
\n  ! & ' ( ) , - . 0 1 2 3 4 5 6 9 : ; ? A-T V W Y Z [ ] a-z æ
```

The texts are First Folio–style editions with early-modern spelling ("vnfold", "liue", "haue",
"Scoena"), where *u/v* and *i/j* are used interchangeably. This is why the vocabulary has no capital `U`
or `X`, `j` occurs only twice and `J` once, and the digits 7 and 8 never occur. The plays are formatted as drama: act/scene headers
("Actus Primus. Scoena Prima."), stage directions ("Enter …", "Exeunt."), and indented, abbreviated
speaker names ("  Ham.", "  Bru.", "  Macb."), followed by verse lines. Case and punctuation were
kept on purpose, so that the model could learn this layout as well as the words.

## 2. Character-to-index and index-to-character dictionaries

```python
chars = sorted(set(text))                               # 74 distinct characters
char_to_idx = {ch: i for i, ch in enumerate(chars)}     # char -> int
idx_to_char = {i: ch for ch, i in char_to_idx.items()}  # int  -> char
```

1. `set(text)` collects every distinct character in the corpus.
2. The set is **sorted**, so the mapping is deterministic: the same corpus always gives the same
   indices, which is required to reload the saved model and generate with it later.
3. `char_to_idx` gives each character its position in the sorted list (0–73). It is used to
   **encode** the corpus and the seed text into integers.
4. `idx_to_char` is the exact inverse, built by swapping keys and values. It is used to **decode**
   the model's predicted indices back into characters during generation.

Example: `{'\n': 0, ' ': 1, '!': 2, '&': 3, "'": 4, '(': 5, ')': 6, ',': 7, '-': 8, '.': 9, …}`, and
the reverse `{0: '\n', 1: ' ', 2: '!', …}`.

## 3. Overlapping training sequences and targets

The whole corpus is first encoded as an integer array with `char_to_idx`. A window of
**40 characters** then slides over it with a **stride (step) of 3**:

```python
starts = np.arange(0, len(encoded) - 40, 3)
X = np.stack([encoded[s:s + 40] for s in starts])   # input: 40 consecutive chars
y = encoded[starts + 40]                             # target: the 41st char
```

* Each input sequence `X[i]` covers characters `s … s+39`, and its target `y[i]` is character `s+40`,
  the character that immediately follows the sequence.
* Consecutive windows overlap by 37 of their 40 characters, so (almost) every position in the text
  is used as a target, with slightly different left context each time.
* This gives **125,169 sequences**: `X` has shape `(125169, 40)` and `y` has shape `(125169,)`.
* Step 3 rather than 1 cuts the dataset, and the training time, by 3× while losing very little,
  because neighbouring windows are almost identical anyway.

The first three pairs:

```
'[The Tragedie of Julius Caesar by Willia' -> 'm'
'e Tragedie of Julius Caesar by William S' -> 'h'
'ragedie of Julius Caesar by William Shak' -> 'e'
```

Targets are stored as integer class indices, not one-hot vectors. With
`sparse_categorical_crossentropy` this gives the same loss but uses about 74× less memory for `y`.

**Train/validation split:** the **last 5%** of the sequences (6,258, from the end of *Macbeth*)
are held out for validation. The split is a **contiguous block**, not a random sample. Because
neighbouring windows share 37 characters, a random split would put almost-identical sequences in
both sets and make the validation loss look too good.

## 4. LSTM model architecture

```
Model: "char_lstm"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┓
┃ Layer (type)                ┃ Output Shape    ┃ Param #  ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━╇━━━━━━━━━━┩
│ char_embedding (Embedding)  │ (None, 40, 64)  │    4,736 │
│ lstm_1 (LSTM)               │ (None, 40, 256) │  328,704 │
│ dropout_1 (Dropout)         │ (None, 40, 256) │        0 │
│ lstm_2 (LSTM)               │ (None, 256)     │  525,312 │
│ dropout_2 (Dropout)         │ (None, 256)     │        0 │
│ next_char (Dense, softmax)  │ (None, 74)      │   19,018 │
└─────────────────────────────┴─────────────────┴──────────┘
Total params: 877,770
```

* **Input:** a sequence of 40 character indices.
* **Embedding (74 → 64):** a learned dense vector for each character. It is equivalent to one-hot
  input followed by a linear layer, but more compact.
* **Two stacked LSTM layers with 256 units each.** The first returns the full sequence
  (`return_sequences=True`), so the second LSTM receives a 256-d vector at each of the 40 time
  steps. The second returns only its final hidden state, which summarises the 40-character context.
  Keras defaults are used: `tanh` activation and `sigmoid` gates.
* **Dropout 0.2** after each LSTM layer, as regularisation.
* **Dense output layer** with 74 units and **softmax**, giving a probability distribution over the
  next character.

**Training configuration**

| Setting | Value |
|---|---|
| Loss | sparse categorical cross-entropy |
| Optimizer | Adam, learning rate 0.002, gradient clipping `clipnorm=1.0` |
| Batch size | 256 (465 batches per epoch) |
| Max. epochs | 30 |
| Callbacks | `ModelCheckpoint` (best `val_loss`), `ReduceLROnPlateau` (×0.5, patience 2), `EarlyStopping` (patience 5, restore best weights) |

## 5. Training results

Training ran on 4 CPU cores in about 155 s per epoch. Early stopping ended the run after
**14 epochs** (38 minutes) and restored the weights from **epoch 9**:

| Epoch | Train loss | Train acc. | Val loss | Val acc. | LR |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.567 | 29.1% | 2.117 | 39.1% | 0.002 |
| 3 | 1.799 | 47.5% | 1.781 | 48.0% | 0.002 |
| 5 | 1.610 | 52.4% | 1.694 | 50.8% | 0.002 |
| 7 | 1.496 | 55.2% | 1.669 | 51.7% | 0.002 |
| **9 (best)** | **1.411** | **57.4%** | **1.664** | **52.6%** | 0.002 |
| 11 | 1.344 | 59.0% | 1.669 | 52.4% | 0.002 |
| 12 | 1.269 | 61.2% | 1.671 | 52.9% | 0.001 |
| 14 | 1.183 | 63.5% | 1.680 | 53.3% | 0.0005 |

The model's top-1 next-character prediction is correct about 53% of the time on unseen text, where
picking at random would be right 1.4% of the time (1/74). A validation loss of 1.66 nats is a
perplexity of about 5.3 characters.

## 6. Generated text

All three samples use the **same seed**, the opening of Hamlet's soliloquy taken from the corpus
(`"Ham. To be, or not to be, that is the Qu"`, 40 characters). Each sample generates
**400 characters**, with the same random-number seed. The generated text starts right after the
seed.

**Temperature 0.2**

```
Ham. To be, or not to be, that is the Queene the selfe,
The serue the street of the street Of the Senall,
That he haue should be good in the selfe,
And the present did me the Conueressience
To make the father then the worst of the Senall,
And the present of the street me to the Contraine,
And the free my Lord

   Cassi. I haue not me what he we would haue heere

   Cassi. The euery will the father of the Soule,
And then the prechaces of
```

**Temperature 0.7**

```
Ham. To be, or not to be, that is the Queene
To come the Contryus name. I haue should ele day,
The Flames made of Caesar, that is done that:
Should I haue should be in excord Doore my Lord

   Ham. That I doe we friends, that hath heere then:
Be doe the precon'd with the witne.

Exeunt.


Scena Scan. Get Scaena man

   Bru. But welcome, or liue of my death,
That shall be done vnto this Heauen to the Conuille,
For more they way bright in
```

**Temperature 1.2**

```
Ham. To be, or not to be, that is the Queene
or I further thinke did out him in'tatast Vnda, not if sleepe,
And that prophoe, sife shall a words: Madne him:
Sir, Sifiill, what we?
  Sol. My by me, our thands eyes vn'twoosigely

   Bar. No, to a Kenare Ssot,
When you kne iust loads, her heart begol'd
What daide Messenoull King, Lucolly?
  Oll. I me in heart words: in common.

  Bru. Treech, hearke, I am speepe feare througriuene'ne
Nog,
```

### Simple measurements of the samples

To support the qualitative evaluation, each sample's words were checked against the vocabulary of
the three plays. "Repeated bigrams" counts how often a word pair occurs again after its first
occurrence.

| Temperature | Words | Real words (in corpus) | Distinct / total words | Repeated bigrams | Most frequent word |
|---:|---:|---:|---:|---:|---|
| 0.2 | 79 | **94%** | 49% | **14** | "the" ×19 |
| 0.7 | 77 | 91% | 73% | 2 | "the", "that" ×5 |
| 1.2 | 70 | 70% | **87%** | 0 | "i" ×3 |

## 7. Qualitative evaluation

**What the model learned well (all temperatures):**

* **Spelling and the early-modern orthography.** Almost all generated words are real, and they are
  spelled the Folio way: *haue, heere, vnto, Heauen, liue, euery, selfe, doe, Queene, serue*. The
  model has learned the u/v convention ("vnto", "Heauen") purely from characters.
* **Dramatic layout.** It writes line breaks after verse lines of plausible length, blank lines
  between speeches, indented speaker names in the correct "Name." form, with real characters from
  all three plays (*Ham.*, *Bru.*, *Cassi.*, *Bar.*), stage directions (*Exeunt.*), and even an
  attempt at a scene header (*"Scena Scan. Get Scaena man"*).
* **Local syntax.** It produces short grammatical fragments: *"That he haue should be good in the
  selfe"*, *"The Flames made of Caesar, that is done that"*, *"Bru. But welcome, or liue of my
  death, / That shall be done vnto this Heauen"*. Capitalised nouns follow determiners ("the Queene",
  "the Soule", "my Lord"), and punctuation is usually followed by a capital letter or a line break.

**Coherence:** poor beyond a few words. No sentence carries a meaning across a line, and characters
from different plays are mixed together (Hamlet's soliloquy leads to *Cassius* and *Brutus* from
*Julius Caesar*; *Barnardo*, from Hamlet, is followed by a "King"). The model has no notion of topic,
plot or who is speaking to whom. Its context is only 40 characters, about 7–8 words, so it cannot
keep anything consistent for longer than that.

**Grammatical correctness:** good at the level of word pairs and short phrases, but most full
clauses break down: *"I haue not me what he we would haue heere"*, *"I haue should ele day"*,
*"That I doe we friends"*. Function words appear in plausible places, but verb agreement and
argument structure are often wrong (*"he haue"*, *"the street me to the Contraine"*).

**Repetition:** strongly dependent on temperature.
* At **T = 0.2**, the model keeps choosing the most likely continuation and falls into loops:
  *"the street of the street"*, *"the Senall"* twice, *"And the present …"* twice, *"the father"*
  twice, *"the selfe"* twice. "the" makes up 24% of all words, and 14 word pairs recur.
* At **T = 0.7**, repetition mostly disappears (2 repeated bigrams), apart from favourite fillers
  such as *"I haue should"*.
* At **T = 1.2**, there is no repetition at all, but the text becomes noisy.

**Invented words:** at every temperature the model sometimes produces plausible-looking non-words,
such as *Conueressience*, *Senall*, *Contraine* (T 0.2), *Contryus*, *excord*, *Conuille* (T 0.7).
At T 1.2 they become frequent and much less English-like (*vn'twoosigely*, *througriuene'ne*,
*Lucolly*, *Ssot*), and it invents speaker names (*Sol.*, *Oll.*).

## 8. Effect of the sampling temperature

At each step the model outputs probabilities *p<sub>i</sub>*. Before sampling they are rescaled as

  *p'<sub>i</sub> ∝ exp( log p<sub>i</sub> / T )*

* **T < 1 (0.2)** sharpens the distribution: likely characters become even more likely. As T → 0
  this becomes greedy *argmax* decoding. The output is **safe but dull**: 94% real words, but low
  diversity (49% distinct words) and the repetitive loops shown above. The model keeps returning to
  high-frequency patterns ("the … of the …", "And the …").
* **T ≈ 0.7** keeps most of the probability on sensible options but still lets less likely
  characters through. This gave the **best balance**: 91% real words, varied vocabulary (73%
  distinct), and the most "play-like" text, with speeches, an *Exeunt*, and a new scene.
* **T > 1 (1.2)** flattens the distribution, so unlikely characters get noticeable probability.
  Diversity is highest (87% distinct words, no repetition), but **quality falls**: only 70% of words
  are real, and spelling errors compound. One wrong character puts the 40-character context into
  an unusual state, which makes the next mistake more likely.

In short, temperature trades **quality and coherence (low T)** against **diversity and novelty
(high T)**. For this model, 0.5–0.8 is the most useful range.

## 9. Challenges and how they were addressed

1. **Training time on CPU.** No GPU was available. The first test configuration (batch 128) took
   about 225 s per epoch. It was addressed by:
   * using a stride of 3 instead of 1 when building the sequences (3× fewer samples, almost no
     information lost);
   * using an Embedding layer with integer inputs and sparse targets instead of one-hot tensors,
     which saves memory and computation;
   * increasing the batch size to 256 (about 155 s per epoch);
   * using early stopping, so training ended after 14 epochs instead of running all 30.
2. **Slow generation.** Calling `model.predict` once per generated character is slow because of
   per-call overhead. The single forward pass was wrapped in a compiled `tf.function`, which made
   generating 3 × 400 characters fast.
3. **Overfitting.** The corpus is small (375 k characters) for an 878 k-parameter model. From
   epoch 9 onwards the training loss kept falling (1.41 → 1.18) while the validation loss rose
   slightly (1.664 → 1.680). This was handled with dropout (0.2), `ReduceLROnPlateau`, and
   `EarlyStopping` with `restore_best_weights`, so the final model is the epoch-9 model with the
   best validation loss.
4. **A misleading validation set.** Because neighbouring windows overlap, a random
   `validation_split` would leak almost-identical sequences into validation. A contiguous held-out
   block at the end of the corpus was used instead.
5. **Stability.** LSTMs can suffer from exploding gradients, so Adam was used with gradient
   clipping (`clipnorm=1.0`). Loss curves were smooth throughout.
6. **Corpus download.** NLTK's downloader refused to fetch the corpus through the network proxy at
   first. This was fixed by explicitly allowing proxied downloads (`NLTK_ALLOW_PROXIED_URLOPEN=1`).

## 10. Limitations and possible improvements

**Limitations**

* **Short context (40 characters ≈ 7 words).** The model cannot track a topic, a speaker, or even
  a whole verse line, which explains the lack of coherence.
* **Character-level modelling** spends most of its capacity learning spelling. Every word has to be
  "spelled out" correctly, and one wrong character (especially at high T) can derail the rest of the
  word.
* **Small corpus.** Three plays give only about 375 k characters, so the model overfits after about
  9 epochs and its vocabulary is limited to what those plays contain.
* **No semantic or global structure:** meaning, plot and metre are not modelled. Characters from
  different plays are mixed.
* **Plain temperature sampling** has a long tail. Even at T 0.7 an unlikely character is sometimes
  chosen and produces a non-word.

**Possible improvements and further experiments**

1. **Larger training corpus.** Add the complete works of Shakespeare (about 5 MB on Project
   Gutenberg), or pre-train on other Early Modern English texts (for example the KJV Bible, which is
   also in the NLTK corpus) and then fine-tune on Shakespeare.
2. **More model capacity.** Use 3 LSTM layers, 512 units, or bidirectional encoders for the context,
   but only together with more data, because the current model already overfits.
3. **Longer context.** Use 100+ character windows, or a *stateful* LSTM trained with truncated
   back-propagation through time over consecutive batches, so the hidden state carries information
   across windows.
4. **Stronger regularisation.** Increase dropout, use `recurrent_dropout` inside the LSTM, add
   weight decay, or apply data augmentation such as normalising the u/v and i/j spelling variants.
5. **Word-level or sub-word generation.** Use word or BPE/WordPiece tokens. Every generated unit
   would then be a real word, and the same window would cover more text. The cost is a much larger
   output vocabulary and a problem with rare words.
6. **Better decoding.** Use top-k or nucleus (top-p) sampling to cut off the low-probability tail,
   or beam search, to reduce non-words at moderate temperatures.
7. **Transformer models.** A small character-level or BPE Transformer (GPT-style) with
   self-attention handles long-range dependencies much better than an LSTM.
8. **Systematic evaluation.** Report validation perplexity across hyper-parameter settings, and
   measure, over many seeds, the share of real words and the repetition at several temperatures,
   instead of relying on one sample per temperature.

---

## How to reproduce

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python char_lstm.py                 # trains (up to 30 epochs) and writes outputs/
python char_lstm.py --generate-only # regenerates the samples using outputs/char_lstm.keras
```

If `nltk.download('gutenberg')` fails behind a proxy, set `NLTK_ALLOW_PROXIED_URLOPEN=1`.
