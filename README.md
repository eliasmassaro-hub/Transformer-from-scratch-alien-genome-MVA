# The Alien Genome: a transformer from scratch, and what it learns

A decoder-only transformer written from scratch in PyTorch (RMSNorm, rotary embeddings, causal attention with a sliding window, numerically stable cross-entropy, AdamW training loop), trained on a synthetic "alien genome" and then reverse-engineered: codon length, synonyms, context length, grokking, and finally the arithmetic the model has learned.

Started as a homework for *Foundations of Large Language Models* (Master MVA). **Demo: [`demo.ipynb`](demo.ipynb)** reloads the trained checkpoints and reproduces every figure below.

## Main findings

| Question | Answer, found from the data and the models only |
|---|---|
| Codon length | 5 letters (alphabet of 5 letters, 122 codons used) |
| Synonyms | 61 pairs of codons (= 61 "amino acids"), read from the embedding matrix by cosine similarity |
| Context needed | the last 2 codons: cutting attention to the last codon drops validation accuracy to 0.9%, 2 codons give 99.1%, full attention 99.4% |
| Loss floor | ln 2 ≈ 0.693 (a pair's two codons are equiprobable); the generic model is only 0.036 nats above it |
| Hidden rule | amino acids are elements of Z/61Z (p = 61) and follow **x<sub>t</sub> = x<sub>t-1</sub> + x<sub>t-2</sub> + 32 (mod 61)** |
| Learned mechanism | embeddings sit on circles: 3 Fourier frequencies (11, 30, 1) carry 72% of the energy (top 5: 91%) |

### 1. Synonyms are visible in the embeddings

Two codons are synonyms when each is the other's nearest neighbour (centred cosine similarity). Sorting the codons by pair makes the structure obvious.

![synonyms](figures/synonyms.png)

### 2. Only the previous codon matters

Cutting the attention window of the generic model (d=128, 1 layer, 4 heads, 228,224 parameters) at inference time:

| w = 1 | w = 2 | w = 3 | full |
|---|---|---|---|
| 0.0088 | 0.9914 | 0.9934 | 0.9938 |

The four heads look at the diagonal and sub-diagonal only:

![attention](figures/cartes_attention.png)

### 3. Memorization, then generalization (grokking)

A tiny model (d=16, 1 layer, window 2) memorizes the training set by step 1000 and generalizes around step 10,000. Weight decay controls this (20k steps, lr 1e-3, batch 128):

| Weight decay | Best validation accuracy | Behaviour |
|---|---|---|
| 0.1 | 0.50 | partial, unstable generalization |
| 0.3 | 0.81 | clear generalization, plateau |
| **0.5** | **1.000** | memorizes by step 1000, generalizes by step ~10,000 |
| 1.0 | 0.06 | too strong, training itself degrades |

![grokking](figures/grokking.png)

### 4. The model has learned addition modulo 61

Asking the final model for the next amino acid after every pair gives a 61×61 table. It is a Latin square (each row and column is a permutation), whereas the memorized checkpoint's table is not (0 permutation rows out of 61). Relabelling the amino acids along the cycle of the "add one" permutation turns it into `(x + y + 32) mod 61`:

![operation table](figures/operation_table.png)

Greedy generation from random starting codons follows the rule on 100% of generated codons.

### 5. How the network does it: Fourier circles

The embeddings concentrate their energy on a few frequencies: each amino acid is placed on circles, and rotations compose by adding angles.

![fourier](figures/fourier.png)

Projected on the plane of the strongest frequency (k = 11), the 61 embeddings form a circle:

![circle](figures/fourier_circle.png)

## Run it

```bash
uv sync                      # or: pip install torch numpy matplotlib safetensors huggingface_hub jupyter
uv run jupyter lab demo.ipynb
```

Sections of the notebook marked *(needs corpus)* download the dataset from the Hugging Face Hub (`dlouapre/alien-genome`); the rest only uses the checkpoints in `checkpoints/`.

To retrain: `python -m alien.train generic` or `python -m alien.train focused` (hyperparameters at the top of `alien/train.py`).

## Layout

| Path | Content |
|---|---|
| `alien/data.py` | codon-length detection, vocabulary, encoding |
| `alien/model.py` | transformer: RMSNorm, RoPE, windowed causal attention, MLP |
| `alien/train.py` | batching, stable cross-entropy, amino-acid accuracy, training loop |
| `alien/analysis.py` | synonym discovery, Fourier energy, rule recovery |
| `alien/checkpoint.py` | checkpoint format (provided with the assignment) |
| `checkpoints/` | generic model, focused model (memorized and final) and the weight-decay sweep |
| `figures/` | figures used here |
| `answers.json` | results (synonyms, windows, p, rule, labels, key frequencies) |

## Credits

Assignment and dataset by the course staff (MVA, *Foundations of Large Language Models*). `alien/checkpoint.py` and `load_split` come with the assignment. The problem statement and the test suite are not redistributed.
