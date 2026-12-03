"""
Embeddingy sekvencí z natrénovaných modelů a jednoduché úlohy nad nimi (E3/E4).

    from dnalm.embeddings import load_run, embed
    model, tok = load_run(P.checkpoints / "S_bpe_600")
    E = embed(model, tok, seqs)            # {"mean_last": (n, d), "cls_last": ..., "mean_mid": ..., ...}

Embedding okna:
  mean  průměr skrytých stavů přes tokeny sekvence (bez [CLS], [SEP] a [PAD]),
  cls   skrytý stav tokenu [CLS].
Vrstvy:
  last  výstup poslední vrstvy (po final_norm), tj. vstup MLM hlavy,
  mid   výstup prostřední vrstvy; bývá obecnější, protože poslední vrstva se
        specializuje na předpověď zamaskovaných tokenů.

Úlohy nad embeddingy (bez dalších dat, štítky jsou ve souborech s okny):
  ridge_r2       lineární sonda (ridge regrese) – jak dobře jde z embeddingu odhadnout
                 vlastnost okna (podíl GC, podíl repetic),
  kmer_profile   referenční příznaky: normované četnosti k-merů (základní linie sondy),
  rc_metrics     podobnost embeddingu sekvence a jejího reverzního komplementu.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import torch

from dnalm.models.encoder import DNAForMaskedLM
from dnalm.tokenizers import load_tokenizer
from dnalm.tokenizers.base import CLS_ID, PAD_ID, SEP_ID

POOLINGS = ("mean", "cls")
LAYERS = ("last", "mid")


def load_run(run_dir, which: str = "final", device=None):
    """Model a tokenizér z checkpoints/<běh>/<which>/ (which = final nebo best)."""
    d = Path(run_dir) / which
    model = DNAForMaskedLM.load(str(d), map_location="cpu").eval()
    tok = load_tokenizer(str(d / "tokenizer"))
    if device is not None:
        model.to(device)
    return model, tok


def _autocast_dtype(device: torch.device):
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    return None  # MPS a CPU: fp32


@torch.no_grad()
def embed(
    model: DNAForMaskedLM,
    tok,
    seqs: list[str],
    batch_size: int = 64,
    poolings=POOLINGS,
    layers=LAYERS,
    device=None,
) -> dict[str, np.ndarray]:
    """Embedding každé sekvence; klíče '<pooling>_<layer>', hodnoty float32 pole (n, hidden)."""
    device = torch.device(device) if device is not None else next(model.parameters()).device
    model.to(device).eval()
    dtype = _autocast_dtype(device)
    n_layers = model.cfg.num_layers
    layer_index = {"last": -1, "mid": n_layers // 2}  # hidden_states[0] = embedding vrstvy
    need_hidden = any(lay != "last" for lay in layers)
    out = {f"{p}_{lay}": [] for p in poolings for lay in layers}
    for start in range(0, len(seqs), batch_size):
        batch = tok.encode_batch(seqs[start : start + batch_size])
        ids = torch.as_tensor(batch["input_ids"], dtype=torch.long, device=device)
        mask = torch.as_tensor(batch["attention_mask"], dtype=torch.long, device=device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            enc = model.encoder(ids, mask, output_hidden_states=need_hidden)
        content = (mask.bool() & (ids != CLS_ID) & (ids != SEP_ID) & (ids != PAD_ID)).unsqueeze(-1)
        for lay in layers:
            h = (enc.last_hidden_state if lay == "last" else enc.hidden_states[layer_index[lay]]).float()
            if "mean" in poolings:
                s = (h * content).sum(1) / content.sum(1).clamp(min=1)
                out[f"mean_{lay}"].append(s.cpu().numpy())
            if "cls" in poolings:
                out[f"cls_{lay}"].append(h[:, 0].cpu().numpy())
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}


# ----------------------------------------------------------------------------- úlohy


def kmer_profile(seqs: list[str], k: int = 4) -> np.ndarray:
    """Relativní četnosti všech 4^k k-merů (překrývajících se) v každé sekvenci."""
    index = {"".join(p): i for i, p in enumerate(itertools.product("ACGT", repeat=k))}
    X = np.zeros((len(seqs), len(index)), dtype=np.float32)
    for row, s in enumerate(seqs):
        s = s.upper()
        for i in range(len(s) - k + 1):
            j = index.get(s[i : i + k])
            if j is not None:
                X[row, j] += 1
        X[row] /= max(X[row].sum(), 1)
    return X


def ridge_r2(X_train, y_train, X_test, y_test, alphas=None) -> tuple[float, float]:
    """
    Lineární sonda: standardizace příznaků + RidgeCV (alfa vybraná křížovou validací
    jen na trénovací části). Vrací (R² na testovací části, zvolená alfa).
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    alphas = np.logspace(-2, 5, 15) if alphas is None else alphas
    pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    pipe.fit(X_train, y_train)
    return float(r2_score(y_test, pipe.predict(X_test))), float(pipe[-1].alpha_)


def _unit(X):
    X = X - X.mean(0, keepdims=True)  # centrování: kosinus pak nejde nahoru jen kvůli společnému posunu
    return X / np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-12)


def rc_metrics(E_fwd: np.ndarray, E_rc: np.ndarray, seed: int = 0) -> dict[str, float]:
    """
    Jak model vnímá sekvenci a její reverzní komplement (stejná DNA, druhé vlákno).
      cos_rc       průměrný kosinus embeddingu okna a jeho RC (po centrování),
      cos_random   průměrný kosinus embeddingu okna a RC jiného, náhodného okna,
      rc_top1      podíl oken, jejichž nejbližší RC embedding je právě jejich vlastní RC.
    """
    U = _unit(np.vstack([E_fwd, E_rc]))
    A, B = U[: len(E_fwd)], U[len(E_fwd) :]
    perm = np.random.default_rng(seed).permutation(len(A))
    perm = np.where(perm == np.arange(len(A)), (perm + 1) % len(A), perm)
    sims = A @ B.T
    return {
        "cos_rc": float(np.mean(np.sum(A * B, 1))),
        "cos_random": float(np.mean(np.sum(A * B[perm], 1))),
        "rc_top1": float(np.mean(sims.argmax(1) == np.arange(len(A)))),
    }
