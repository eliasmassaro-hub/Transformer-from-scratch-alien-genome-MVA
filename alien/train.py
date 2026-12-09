"""Part 3: training.

The three functions at the top are unit-tested. The training script below them is yours to write and organize as
you like (here, in a notebook, or in other files); the grader only sees the checkpoints it produces, saved with
alien.checkpoint.save_checkpoint.
"""

import argparse
import json
import os
import time

import torch
import matplotlib.pyplot as plt
from .checkpoint import save_checkpoint
from .data import build_vocabulary, encode, find_codon_length, load_split
from .model import ModelConfig, TransformerLM, count_parameters


def get_batch(data: torch.Tensor, batch_size: int, generator: torch.Generator | None = None):
    """A batch of batch_size sequences drawn at random (with replacement) from the rows of data, of shape (N, T).
    Returns (x, y), each of shape (batch_size, T - 1): x is the sequence without its last codon, y without its
    first codon, so that y[:, t] is the codon that follows x[:, t]. Use `generator` for the random draw."""
    N=data.shape[0]
    idx=torch.randint(0,N,(batch_size,),generator=generator)
    rows=data[idx]
    x=rows[:,:-1]
    y=rows[:,1:]
    return x,y


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy loss, for logits of shape (N, V) and targets of shape (N,) (token ids).
    Do not use F.cross_entropy or F.log_softmax. It must be stable for large logits."""
    #−log p_c = −log(exp(z_c) / Σ exp(z_j)) = −z_c + log Σ exp(z_j)
    #Pour que exp trop grand ne fasse pas d'erreur numérique: log Σ exp(z_j) = m + log Σ exp(z_j − m) avec m = max(z)
    m=torch.max(logits,dim=-1,keepdim=True)[0]
    somme=torch.sum(torch.exp(logits-m),dim=-1,keepdim=True)
    lse=m+torch.log(somme)
    z_c=logits.gather(-1,targets.unsqueeze(-1))
    loss=lse-z_c
    c_e=loss.mean()
    return c_e



def amino_acid_accuracy(logits: torch.Tensor, targets: torch.Tensor, amino_acid_of: torch.Tensor) -> float:
    """Accuracy at the level of amino acids, for logits of shape (N, V) and targets of shape (N,).

    amino_acid_of[i] is the amino acid (an integer from 0 to A - 1) of codon i. The probability of an amino acid is
    the sum of the probabilities (softmax of the logits) of its codons. A prediction is correct when the most
    probable amino acid is the amino acid of the target codon."""
    #Une proba par codon pour le token suivant, on veut une proba par acide aminé.
    #On dit que la proba d'un acide aminé est la somme des proba de ses codons
    #L'acide aminé prédit est celui dont cette somme est la plus grande
    A = int(amino_acid_of.max()) + 1 #nombre de classes d'acide aminé
    probabilite_codon=torch.softmax(logits,dim=-1)
    #Matrice de taille V*A qui dit quel codon est dans quelle classe en one hot
    matrix_one_hot=torch.nn.functional.one_hot(amino_acid_of, num_classes=A).to(dtype=probabilite_codon.dtype,device=probabilite_codon.device)
    #Le produit de cette matrice avec proba donne somme des proba par acide aminé
    somme_amine=probabilite_codon@matrix_one_hot
    amino_predit=torch.argmax(somme_amine,dim=-1)
    amino_vrai=amino_acid_of[targets]
    return (amino_predit==amino_vrai).float().mean().item()



###############################################################################################################################################################################



# Write your training script here (see Part 3 of the handout).
"""Nombre de paramètres du modèle: embeddings=V*d, unembedding=V*d,Norme finale=d 
Par bloc: attention=4*d^2,(q,k,v,out chacune d^2), MLP=2*d*d_mlp (up d*d_mlp down d*d_mlp), deux normes=2*d
Total=2Vd+d+n_layers(4d^2+2d*d_mlp+2*d) avec V=taille vocab et d=d_model"""

# Hyperparamètres
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.1
BATCH_SIZE = 128  # à fixer
N_STEPS = 25000
EVAL_EVERY = 2000
N_TRAIN_EVAL = 1000  # nb de séquences de train utilisées pour l'évaluation
SEED = 0


@torch.no_grad()
def evaluate(model, ids,amino_acid_of=None):
    """Renvoie la loss et la précision du modèle sur `ids`."""
    x, y = ids[:, :-1], ids[:, 1:]
    logits = model(x)[:, 1:]
    targets = y[:, 1:]
    loss = cross_entropy(logits, targets).item()
    accuracy = (logits.argmax(-1) == targets).float().mean().item()
    accuracy_amino=None
    if amino_acid_of is not None:
        accuracy_amino=amino_acid_accuracy(logits,targets,amino_acid_of)
    return loss, accuracy,accuracy_amino


def load_data():
    """Charge et encode les données de train et de validation."""
    train = load_split("train")
    valid = load_split("valid")
    codon_length = find_codon_length(train)
    vocab = build_vocabulary(train, codon_length)
    train_ids = encode(train, vocab, codon_length)
    valid_ids = encode(valid, vocab, codon_length)
    return train_ids, valid_ids, vocab


def train_model(model, train_ids, valid_ids,lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, 
                n_steps=N_STEPS, eval_every=EVAL_EVERY,n_train_eval=N_TRAIN_EVAL,amino_acid_of=None,
                save_every=None,vocab=None,save_dir=None):
    """Entraîne le modèle et renvoie l'historique des évaluations."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    generator = torch.Generator().manual_seed(SEED)
    train_eval_ids = train_ids[:n_train_eval]
    history = {
        "step": [],
        "train_loss": [],
        "valid_loss": [],
        "train_accuracy": [],
        "valid_accuracy": [],
        "valid_amino_acc":[],
        "train_amino_acc":[]
    }

    for step in range(n_steps):
        x, y = get_batch(train_ids, batch_size=BATCH_SIZE, generator=generator)
        logits = model(x)
        loss = cross_entropy(logits[:, 1:], y[:, 1:])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % eval_every == 0:
            model.eval()
            valid_loss, valid_acc,valid_amino_acc = evaluate(model, valid_ids,amino_acid_of)
            train_loss, train_acc,train_amino_acc = evaluate(model, train_eval_ids,amino_acid_of)
            model.train()

            history["step"].append(step)
            history["train_loss"].append(train_loss)
            history["valid_loss"].append(valid_loss)
            history["train_accuracy"].append(train_acc)
            history["valid_accuracy"].append(valid_acc)
            history["valid_amino_acc"].append(valid_amino_acc)
            history["train_amino_acc"].append(train_amino_acc)
            print(f"step:{step}, train_loss:{train_loss:.3f}, valid_loss:{valid_loss:.3f}, "
                  f"train_accuracy:{train_acc:.3f}, valid_accuracy:{valid_acc:.3f}")
            if amino_acid_of is not None:
                print(f"train_amino_accuracy:{train_amino_acc:.3f},valid_amino_accuracy:{valid_amino_acc:.3f}")
            if save_dir is not None:
                save_checkpoint(model, f"{save_dir}/step_{step}", step, vocab)
    return history


def plot_curves(steps, train_values, valid_values, name, path):
    """Trace les courbes train / validation et les enregistre dans `path`."""
    plt.plot(steps, train_values, label=f"training {name}")
    plt.plot(steps, valid_values, label=f"validation {name}")
    plt.xlabel("step")
    plt.ylabel(name)
    plt.legend()
    plt.savefig(path)
    plt.close()

def load_amino_acids(vocab):
    with open("answers.json") as f:
        answers=json.load(f)
    index={}
    for i,codon in enumerate(vocab):
        index[codon]=i
    amino_acid_of = torch.zeros(len(vocab), dtype=torch.long)
    for k,pair in enumerate(answers["synonyms"]):
        for codon in pair:
            amino_acid_of[index[codon]] = k
    return amino_acid_of

    

def main():
    torch.manual_seed(SEED)
    # Modèle générique (d = 128, 1 couche, 4 têtes, d_mlp = 512, lr 1e-3, wd 0,1, batch 128, 25 000 pas)
    train_ids, valid_ids, vocab = load_data()
    d_model=128
    n_layers=1
    n_heads=4
    d_mlp=512
    attn_window=0
    rope_base=10000
    config = ModelConfig(
        vocab_size=len(vocab),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_mlp=d_mlp,
        attn_window=attn_window,
        rope_base=rope_base,
    )
    model = TransformerLM(cfg=config)

    start = time.time()
    history = train_model(model, train_ids, valid_ids)
    print(time.time() - start)

    tag = (
        f"d{config.d_model}_L{config.n_layers}_h{config.n_heads}"
        f"_mlp{config.d_mlp}_lr{LEARNING_RATE}_wd{WEIGHT_DECAY}"
        f"_bs{BATCH_SIZE}_n{N_STEPS}_attn_window{attn_window}"
    )
    save_checkpoint(model, f"checkpoints/{tag}", N_STEPS - 1, vocab)

    os.makedirs("figures", exist_ok=True)
    plot_curves(history["step"], history["train_loss"], history["valid_loss"],
                "loss", f"figures/loss_{tag}.png")
    plot_curves(history["step"], history["train_accuracy"], history["valid_accuracy"],
                "precision", f"figures/precision_{tag}.png")


def main_focused():
    torch.manual_seed(SEED)
    # Modèle focused (d = 16, 1 couche, 4 têtes, d_mlp = 512, attn_window = 2, rope_base = 10000)
    N_TRAIN_EVAL_FOCUSED=2000
    train_ids, valid_ids, vocab = load_data()
    amino_acid_of=load_amino_acids(vocab)
    d_model=16
    n_layers=1
    n_heads=4
    d_mlp=512
    attn_window=2
    rope_base=10000
    config = ModelConfig(
        vocab_size=len(vocab),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_mlp=d_mlp,
        attn_window=attn_window,
        rope_base=rope_base,
    )
    model = TransformerLM(cfg=config)
    learning_rate=1e-3
    weight_decay=0.5
    n_steps=20000
    eval_every=1000
    tag = (f"FOCUSED_"
        f"d{config.d_model}_L{config.n_layers}_h{config.n_heads}"
        f"_mlp{config.d_mlp}_lr{learning_rate}_wd{weight_decay}"
        f"_bs{BATCH_SIZE}_n{n_steps}_attn_window{attn_window}"
    )
    save_dir=f"checkpoints/{tag}"
    start = time.time()

    history = train_model(model, train_ids, valid_ids,lr=learning_rate, 
                          weight_decay=weight_decay, n_steps=n_steps, 
                          eval_every=eval_every,n_train_eval=N_TRAIN_EVAL_FOCUSED,amino_acid_of=amino_acid_of,save_dir=save_dir,vocab=vocab)
    print(time.time() - start)

    save_checkpoint(model, f"checkpoints/{tag}", n_steps - 1, vocab)

    os.makedirs("figures", exist_ok=True)
    plot_curves(history["step"], history["train_loss"], history["valid_loss"],
                "loss", f"figures/loss_{tag}.png")
    plot_curves(history["step"], history["train_accuracy"], history["valid_accuracy"],
                "precision", f"figures/precision_{tag}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["generic", "focused"])
    args = parser.parse_args()
    if args.mode == "generic":
        main()
    elif args.mode=="focused":
        main_focused()

