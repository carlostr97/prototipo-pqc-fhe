"""Verifica incrociata per il §5.4: confronta le configurazioni usando SOLO il
training set (il test set non viene mai toccato).

Il training set e' diviso in 5 blocchi per campione (tutti i dump dello stesso
malware stanno nello stesso blocco). A turno 4 blocchi addestrano e 1 verifica.
La divisione e' ripetuta con semi diversi. Le feature sono riordinate ogni
volta sui soli blocchi di addestramento. Modello quantizzato, in chiaro.

Uso, nella cartella di train_model.py:
    python verifica_incrociata.py --csv dataset/Obfuscated-MalMem2022.csv
Risultato: verifica_incrociata.csv
"""
import argparse

import numpy as np
import pandas as pd
from concrete.ml.sklearn import XGBClassifier as FheXGB

import train_model as tm

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--ripetizioni", type=int, default=5)
ap.add_argument("--blocchi", type=int, default=5)
ap.add_argument("--alberi", type=int, default=10)
ap.add_argument("--n-bits", type=int, default=4)
args = ap.parse_args()

X, y, gruppi, _ = tm.carica_dati(args.csv)
tr, _ = tm.dividi(X, y, gruppi)
X, y, gruppi = X[tr], y[tr], gruppi[tr]
unici = pd.unique(gruppi)

righe = []
for rip in range(args.ripetizioni):
    perm = np.random.default_rng(tm.SEED + rip).permutation(len(unici))
    blocco = pd.Series(perm % args.blocchi, index=unici)[gruppi].to_numpy()
    for b in range(args.blocchi):
        a, v = np.where(blocco != b)[0], np.where(blocco == b)[0]
        assert not set(gruppi[a]) & set(gruppi[v])
        for prof in (3, 5):
            ordine = tm.classifica_feature(X[a], y[a], args.alberi, prof)
            for k in (10, 20):
                sel = ordine[:k]
                m = FheXGB(n_bits=args.n_bits, n_estimators=args.alberi, max_depth=prof)
                m.fit(X[a][:, sel], y[a])
                p = m.predict(X[v][:, sel])
                righe.append({"ripetizione": rip, "blocco": b, "k": k, "profondita": prof,
                              "righe": len(v), "accuratezza": float((p == y[v]).mean()),
                              "falsi_positivi": int(((p == 1) & (y[v] == 0)).sum()),
                              "falsi_negativi": int(((p == 0) & (y[v] == 1)).sum())})
        print(f"\r  ripetizione {rip + 1}/{args.ripetizioni}, blocco {b + 1}/{args.blocchi}",
              end="", flush=True)

t = pd.DataFrame(righe)
t.to_csv("verifica_incrociata.csv", index=False)
g = t.groupby(["k", "profondita"])
print("\n\nErrori per ripetizione = media, sulle ripetizioni, della somma dei blocchi")
print(pd.DataFrame({
    "acc_mediana": g.accuratezza.median(), "acc_media": g.accuratezza.mean(),
    "acc_minima": g.accuratezza.min(),
    "FP_per_ripetizione": g.falsi_positivi.sum() / args.ripetizioni,
    "FN_per_ripetizione": g.falsi_negativi.sum() / args.ripetizioni,
    "blocchi_sotto_0.99": g.accuratezza.apply(lambda s: int((s < 0.99).sum())),
}).round(4).to_string())
print("\nSalvato in verifica_incrociata.csv")
