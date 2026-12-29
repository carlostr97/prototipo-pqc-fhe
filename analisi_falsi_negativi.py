"""Per il §5.4: a quanti malware DISTINTI corrispondono i falsi negativi?

Ogni malware compare nel dataset con circa dieci dump di memoria (§3.2), quindi
i falsi negativi contati sulle righe possono appartenere a pochi campioni.

Uso, nella cartella di train_model.py:
    python analisi_falsi_negativi.py --csv dataset/Obfuscated-MalMem2022.csv
"""
import argparse

import pandas as pd
from concrete.ml.sklearn import XGBClassifier as FheXGB
from xgboost import XGBClassifier as FloatXGB

import train_model as tm

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
args = ap.parse_args()
ALBERI, PROFONDITA = 10, 3

X, y, gruppi, _ = tm.carica_dati(args.csv)
tr, te = tm.dividi(X, y, gruppi)
ordine = tm.classifica_feature(X[tr], y[tr], ALBERI, PROFONDITA)
yte, gte = y[te], gruppi[te]
print(f"Nel test set: {yte.sum()} dump di malware, da {len(set(gte[yte == 1]))} malware distinti\n")

for k in (10, 52):
    sel = ordine[:k]
    for bit in ("virgola mobile", 4, 8):
        if bit == "virgola mobile":
            m = FloatXGB(n_estimators=ALBERI, max_depth=PROFONDITA, random_state=tm.SEED)
        else:
            m = FheXGB(n_bits=bit, n_estimators=ALBERI, max_depth=PROFONDITA)
        m.fit(X[tr][:, sel], y[tr])
        fn = (m.predict(X[te][:, sel]) == 0) & (yte == 1)
        conta = pd.Series(gte[fn]).value_counts()
        dettaglio = ", ".join(f"{h[:8]}: {n} dump su {(gte == h).sum()}" for h, n in conta.items())
        nome = bit if isinstance(bit, str) else f"{bit} bit"
        print(f"k={k}, {nome}: {fn.sum()} falsi negativi da {len(conta)} malware ({dettaglio})")
