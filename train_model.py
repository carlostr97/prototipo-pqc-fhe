"""Addestramento e compilazione FHE del classificatore su CIC-MalMem-2022.

Sostituisce la versione con dati sintetici. Fa questo:
  1. carica il CSV completo (Category, 55 feature, Class);
  2. elimina righe duplicate e feature costanti;
  3. divide train/test PER CAMPIONE (hash nel nome file), non per riga;
  4. ordina le feature per importanza usando solo il train;
  5. --sweep: misura l'impatto di n_bits e del numero di feature k sulle metriche;
  6. altrimenti: addestra con k e n_bits scelti, compila il circuito FHE ed esporta
     i pacchetti client/server in ./fhe_deployment (piu' selected_features.json).

Esempi:
    python train_model.py --csv Obfuscated-MalMem2022.csv --sweep
    python train_model.py --csv Obfuscated-MalMem2022.csv --k 20 --n-bits 4
    python train_model.py --csv Obfuscated-MalMem2022.csv --k 20 --n-bits 4 --fhe-test 5

Richiede Python 3.8-3.12 e concrete-ml==1.9.0 (non funziona con Python 3.13).
"""
import argparse
import json
import os
import re
import resource
import time
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier as FloatXGB

from concrete.ml.sklearn import XGBClassifier as FheXGB

SEED = 42
ID_CAMPIONE = re.compile(r"-([0-9a-fA-F]{32,64})-\d+\.raw$")


def carica_dati(percorso):
    df = pd.read_csv(percorso)
    feat = [c for c in df.columns if c not in ("Category", "Class")]
    n0 = len(df)

    # Righe con feature identiche: nessuna ha classi in conflitto, ma duplicati
    # tra train e test gonfierebbero le metriche.
    df = df.drop_duplicates(subset=feat).reset_index(drop=True)
    n_dup = n0 - len(df)

    # Feature costanti: non portano informazione.
    costanti = [c for c in feat if df[c].nunique() == 1]
    feat = [c for c in feat if c not in costanti]

    # Gruppo = campione di malware (stesso hash). I benigni non hanno un
    # identificativo di campione: ogni riga e' un gruppo a se'.
    hash_ = df["Category"].str.extract(ID_CAMPIONE)[0]
    gruppi = hash_.fillna(pd.Series([f"benign-{i}" for i in range(len(df))]))

    y = (df["Class"] == "Malware").astype(int).to_numpy()
    X = df[feat].to_numpy(dtype=np.float64)
    print(f"Righe: {n0} -> {len(df)} dopo {n_dup} duplicati rimossi; "
          f"feature: {len(feat)} ({len(costanti)} costanti scartate); "
          f"campioni malware distinti: {hash_.nunique()}")
    return X, y, gruppi.to_numpy(), feat


def dividi(X, y, gruppi):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(gss.split(X, y, groups=gruppi))
    assert not set(gruppi[tr]) & set(gruppi[te]), "campioni condivisi tra train e test"
    print(f"Train: {len(tr)} righe | Test: {len(te)} righe "
          f"(malware nel test: {y[te].mean():.1%})")
    return tr, te


def classifica_feature(X_tr, y_tr, n_estimators, max_depth):
    """Indici delle feature ordinati per importanza (gain), calcolata sul solo train."""
    m = FloatXGB(n_estimators=n_estimators, max_depth=max_depth,
                 importance_type="gain", random_state=SEED)
    m.fit(X_tr, y_tr)
    return np.argsort(m.feature_importances_)[::-1]


def metriche(y_vero, y_prev):
    return {
        "accuracy": accuracy_score(y_vero, y_prev),
        "precision": precision_score(y_vero, y_prev, zero_division=0),
        "recall": recall_score(y_vero, y_prev, zero_division=0),  # 1 - falsi negativi
        "f1": f1_score(y_vero, y_prev, zero_division=0),
    }


def sweep(X_tr, y_tr, X_te, y_te, ordine, args):
    righe = []
    for k in args.k_list:
        sel = ordine[:k]
        base = FloatXGB(n_estimators=args.n_estimators, max_depth=args.max_depth,
                        random_state=SEED).fit(X_tr[:, sel], y_tr)
        righe.append({"k": k, "n_bits": "float", **metriche(y_te, base.predict(X_te[:, sel]))})
        for nb in args.n_bits_list:
            m = FheXGB(n_bits=nb, n_estimators=args.n_estimators, max_depth=args.max_depth)
            m.fit(X_tr[:, sel], y_tr)
            righe.append({"k": k, "n_bits": nb, **metriche(y_te, m.predict(X_te[:, sel]))})
            print(f"  k={k:2d} n_bits={nb}: acc={righe[-1]['accuracy']:.4f} "
                  f"recall={righe[-1]['recall']:.4f}")
    tab = pd.DataFrame(righe)
    tab.to_csv(args.out_sweep, index=False)
    print(f"\nRisultati salvati in {args.out_sweep}")
    print(tab.round(4).to_string(index=False))


def addestra_ed_esporta(X_tr, y_tr, X_te, y_te, ordine, feat, args):
    sel = ordine[:args.k]
    nomi = [feat[i] for i in sel]
    Xtr, Xte = X_tr[:, sel], X_te[:, sel]

    m = FheXGB(n_bits=args.n_bits, n_estimators=args.n_estimators, max_depth=args.max_depth)
    m.fit(Xtr, y_tr)
    print("Metriche (modello quantizzato, in chiaro):",
          {k: round(v, 4) for k, v in metriche(y_te, m.predict(Xte)).items()})

    t = time.perf_counter()
    m.compile(Xtr)
    print(f"Compilazione: {time.perf_counter() - t:.1f} s")

    if args.fhe_test:
        n = args.fhe_test
        circ = m.fhe_circuit
        t = time.perf_counter()
        circ.keygen()
        print(f"Generazione chiavi: {time.perf_counter() - t:.1f} s")
        for attr in ("size_of_inputs", "size_of_outputs", "size_of_secret_keys",
                     "size_of_bootstrap_keys", "size_of_keyswitch_keys"):
            val = getattr(circ, attr, None)
            if val is not None:
                print(f"  {attr}: {val / 1e6:.2f} MB")
        t = time.perf_counter()
        p_fhe = m.predict(Xte[:n], fhe="execute")
        dt = (time.perf_counter() - t) / n
        p_clr = m.predict(Xte[:n])
        print(f"Inferenza FHE: {dt:.2f} s/campione su {n} campioni; "
              f"coincide con il chiaro quantizzato: {(p_fhe == p_clr).mean():.0%}")
        div = 1014 * 1024 if sys.platform == "darwin" else 1024
        print(f"Memoria di picco del processo: "
              f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / div:.0f} MB")

    from concrete.ml.deployment import FHEModelDev
    os.makedirs(args.export_dir, exist_ok=True)
    FHEModelDev(path_dir=args.export_dir, model=m).save()
    with open(os.path.join(args.export_dir, "selected_features.json"), "w") as f:
        json.dump({"features": nomi, "n_bits": args.n_bits}, f, indent=2)
    # Campioni di test (25 per classe, valori originali non quantizzati) che il
    # client di prova usa al posto di dati casuali. Non sono nel train.
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([
        rng.choice(np.where(y_te == c)[0], size=min(25, int((y_te == c).sum())), replace=False)
        for c in (0, 1)
    ])
    campioni = pd.DataFrame(Xte[idx], columns=nomi)
    campioni["label"] = y_te[idx]  # 0 = benigno, 1 = malware
    campioni.to_csv(os.path.join(args.export_dir, "test_samples.csv"), index=False)
    print(f"Esportato in {args.export_dir} ({len(nomi)} feature, n_bits={args.n_bits}, "
          f"{len(campioni)} campioni di test)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--sweep", action="store_true", help="misura metriche al variare di k e n_bits")
    ap.add_argument("--k", type=int, default=10, help="numero di feature da usare")
    ap.add_argument("--n-bits", type=int, default=4)
    ap.add_argument("--n-estimators", type=int, default=10)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--k-list", type=int, nargs="+", default=[10, 20, 30, 52])
    ap.add_argument("--n-bits-list", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8])
    ap.add_argument("--fhe-test", type=int, default=0, help="esegui N inferenze reali in FHE")
    ap.add_argument("--export-dir", default="./fhe_deployment")
    ap.add_argument("--out-sweep", default="risultati_sweep.csv")
    args = ap.parse_args()

    X, y, gruppi, feat = carica_dati(args.csv)
    tr, te = dividi(X, y, gruppi)
    ordine = classifica_feature(X[tr], y[tr], args.n_estimators, args.max_depth)
    print("Prime 5 feature per importanza:", [feat[i] for i in ordine[:5]])

    if args.sweep:
        sweep(X[tr], y[tr], X[te], y[te], ordine, args)
    else:
        addestra_ed_esporta(X[tr], y[tr], X[te], y[te], ordine, feat, args)


if __name__ == "__main__":
    main()