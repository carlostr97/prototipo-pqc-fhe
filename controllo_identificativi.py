"""Controllo sulla divisione per campione (§3.2, §4.2, §5.4).

Alcuni nomi di file del dataset contengono un identificativo troncato (21 o 31
caratteri), che l'espressione regolare di train_model.py (32-64) non riconosce:
quei dump finiscono in gruppi separati e lo stesso malware puo' stare sia nel
training sia nel test. Lo script conta i casi e misura se cambiano i risultati,
togliendo quei dump dal training e lasciando intatto il test set.

Uso, nella cartella di train_model.py:
    python controllo_identificativi.py --csv dataset/Obfuscated-MalMem2022.csv
"""
import argparse

import numpy as np
import pandas as pd
from concrete.ml.sklearn import XGBClassifier as FheXGB
from xgboost import XGBClassifier as FloatXGB

import train_model as tm

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
args = ap.parse_args()

X, y, gruppi, _ = tm.carica_dati(args.csv)
tr, te = tm.dividi(X, y, gruppi)

# Stessa pulizia di carica_dati, per recuperare i nomi dei file.
df = pd.read_csv(args.csv)
feat = [c for c in df.columns if c not in ("Category", "Class")]
df = df.drop_duplicates(subset=feat).reset_index(drop=True)
assert len(df) == len(y)
# Identificativo corretto: il nome del file senza il numero finale del dump.
nome = df["Category"].str.replace(r"-\d+\.raw$", "", regex=True).to_numpy()
malware = y == 1
persi = malware & np.array([str(g).startswith("benign-") for g in gruppi])

comuni = set(nome[tr][malware[tr]]) & set(nome[te][malware[te]])
print(f"\nMalware distinti: {len(set(nome[malware]))} (nel test: {len(set(nome[te][malware[te]]))})")
print(f"Con identificativo troncato: {len(set(nome[persi]))} malware, {persi.sum()} dump "
      f"({persi[tr].sum()} nel training, {persi[te].sum()} nel test)")
print(f"Malware presenti sia nel training sia nel test: {len(comuni)}\n")

for titolo, t in (("divisione attuale", tr), ("senza quei dump nel training", tr[~persi[tr]])):
    sel = tm.classifica_feature(X[t], y[t], 10, 3)[:10]
    for n, m in (("virgola mobile", FloatXGB(n_estimators=10, max_depth=3, random_state=tm.SEED)),
                 ("4 bit", FheXGB(n_bits=4, n_estimators=10, max_depth=3))):
        m.fit(X[t][:, sel], y[t])
        p, v = m.predict(X[te][:, sel]), y[te]
        fn = (p == 0) & (v == 1)
        print(f"{titolo}, {n}: accuratezza {(p == v).mean():.4f}, "
              f"FP {((p == 1) & (v == 0)).sum()}, FN {fn.sum()} da {len(set(nome[te][fn]))} malware")
