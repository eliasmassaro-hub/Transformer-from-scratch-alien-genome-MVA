"""Parts 4 and 6: reading the trained models.

All functions take and return numpy arrays (use tensor.detach().cpu().numpy() to convert a tensor).
"""

import numpy as np


def find_synonyms(vectors: np.ndarray) -> list[tuple[int, int]]:
    """Pairs of rows that are each other's most similar row, by cosine similarity after subtracting the mean row.

    vectors has shape (n, d), with one row per codon (for example rows of the embedding matrix). Returns the
    sorted list of pairs (i, j) with i < j such that j is the most similar row to i and i is the most similar row
    to j (a row is never compared with itself)."""
    n=vectors.shape[0]
    d=vectors.shape[1]
    moyenne=np.mean(vectors,axis=0,keepdims=True)
    lignes_normalisees=vectors-moyenne
    #Le cos est egal a produit scalaire/produit des normes, si on normalise à 1 ca devient un produit scalaire
    lignes_normalisees=lignes_normalisees/np.linalg.norm(lignes_normalisees,axis=1, keepdims=True)
    similarite=lignes_normalisees@lignes_normalisees.T
    #On veut exclure la diagonale, les cos sont entre -1,1 donc si on remplace la diagonale par -2 elle sera jamais sélectionnée
    np.fill_diagonal(similarite,-2)
    voisins=np.argmax(similarite,axis=1)
    synonyms=[]
    for i in range(n):
        for j in range(i+1,n):
            if voisins[i]==j and voisins[j]==i:
                synonyms.append((i,j))
    return synonyms




def fourier_energy(rows: np.ndarray) -> np.ndarray:
    """Share of the energy of each frequency k = 1 .. (p-1)/2, for rows of shape (p, d) given in their order
    x = 0 .. p-1 (p odd).

    Subtract the mean row, then compute F[k] = sum_x rows[x] exp(-2 i pi k x / p), a vector of d complex numbers.
    The energy of frequency k is |F[k]|^2 + |F[p-k]|^2, summed over the d dimensions (k and p - k describe the
    same circle). Returns the (p-1)/2 energies divided by their sum."""
    p,d=rows.shape
    rows=rows-rows.mean(axis=0)
    N=(p-1)//2
    F=np.zeros((p,d),dtype=complex)
    X=np.arange(p)
    for k in range((p)):
        F[k]=np.sum(rows*np.exp(-2*1j*np.pi*k*X/p)[:, None],axis=0)
    energies=np.zeros(N)
    for k in range(1,N+1):
        energies[k-1]=np.sum(np.abs(F[k])**2+(np.abs(F[p-k])**2),axis=-1)
    energies=energies/np.sum(energies,axis=-1)
    return energies   


def find_rule(sequences: np.ndarray, p: int) -> tuple[int, int, int]:
    """The coefficients (a, b, c), each in 0 .. p-1, of the rule x_t = (a x_{t-1} + b x_{t-2} + c) mod p that every
    sequence follows. sequences has shape (n, T) and holds integers mod p. You may assume that the rule exists and
    is unique."""
    x2 = sequences[:, 2:]
    x1 = sequences[:, 1:-1]
    x0 = sequences[:, :-2]
    for a in range(p):
        for b in range(p):
            r = (x2 - a*x1 - b*x0)%p 
            if r.min()==r.max():
                c=r.flat[0]
                return int(a),int(b),int(c)
   
    