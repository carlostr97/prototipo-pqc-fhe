"""Misure del Capitolo 5. Va messo nella cartella del prototipo, accanto a
train_model.py e server.py (che non vengono modificati).

Parti:
  A  primitive del canale: ML-KEM-768 (liboqs) e, come confronto, X25519
  B  sessioni complete: avvia server.py e percorre l'intero protocollo con i
     50 campioni di test_samples.csv (25 benigni + 25 malware)
  C  riferimento senza cifratura: stesso modello, in chiaro, stessi 50 campioni
  D  altre configurazioni del modello (k, alberi, profondita') in FHE

Uso (server.py NON deve essere gia' in esecuzione):
    pip install psutil
    python benchmark.py --csv dataset/Obfuscated-MalMem2022.csv

Risultati: benchmark_risultati.json, benchmark_sessioni.csv,
           benchmark_configurazioni.csv
"""
import argparse
import base64
import contextlib
import csv
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from importlib.metadata import version

import numpy as np
import oqs
import psutil
import requests
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from concrete.ml.deployment import FHEModelClient, FHEModelDev, FHEModelServer
from concrete.ml.sklearn import XGBClassifier as FheXGB
from xgboost import XGBClassifier as FloatXGB

import train_model as tm

KEM = "ML-KEM-768"
DEPLOY = "./fhe_deployment"
URL = "http://127.0.0.1:8080"
URL_CHIARO = "http://127.0.0.1:8081"
ora = time.perf_counter


def cronometra(f, *a):
    t = ora()
    r = f(*a)
    return r, (ora() - t) * 1000  # millisecondi


def sintesi(valori):
    v = np.asarray(valori, dtype=float)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {"n": len(v), "mediana": med, "q1": q1, "q3": q3,
            "media": v.mean(), "min": v.min(), "max": v.max()}


def stampa(nome, s, unita="ms"):
    print(f"  {nome:<40} {s['mediana']:>11.4f} {unita}  [{s['q1']:.4f} - {s['q3']:.4f}]  n={s['n']}")


# ---------------------------------------------------------------- parte A
def parte_a(n, scarto):
    print(f"\n[A] Primitive del canale ({n} ripetizioni, prime {scarto} scartate)")
    t = {k: [] for k in ("mlkem_keygen", "mlkem_encaps", "mlkem_decaps",
                         "x25519_keygen", "x25519_exchange")}
    raw = (serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    for i in range(n + scarto):
        with oqs.KeyEncapsulation(KEM) as srv, oqs.KeyEncapsulation(KEM) as cli:
            pk, a = cronometra(srv.generate_keypair)
            (ct, ss1), b = cronometra(cli.encap_secret, pk)
            ss2, c = cronometra(srv.decap_secret, ct)
            assert ss1 == ss2
        kc, d = cronometra(X25519PrivateKey.generate)
        ks = X25519PrivateKey.generate()
        pub = ks.public_key().public_bytes(*raw)
        s1, e = cronometra(lambda: kc.exchange(X25519PublicKey.from_public_bytes(pub)))
        assert s1 == ks.exchange(kc.public_key())
        if i >= scarto:
            for k, v in zip(t, (a, b, c, d, e)):
                t[k].append(v)
    ris = {k: sintesi(v) for k, v in t.items()}
    for k, s in ris.items():
        stampa(k, s)
    ris["dimensioni_byte"] = {"mlkem_chiave_pubblica": len(pk), "mlkem_ciphertext": len(ct),
                              "segreto": len(ss1), "x25519_chiave_pubblica": len(pub)}
    print("  dimensioni (byte):", ris["dimensioni_byte"])
    return ris


# ---------------------------------------------------------------- parte B
class Memoria:
    """Campiona ogni 5 ms la memoria residente (RSS) di un processo."""

    def __init__(self, pid):
        self.p = psutil.Process(pid)
        self.picco = 0
        self.attivo = True
        self.th = threading.Thread(target=self._giro, daemon=True)
        self.th.start()

    def mb(self):
        return self.p.memory_info().rss / 1e6

    def _giro(self):
        while self.attivo:
            with contextlib.suppress(psutil.Error):
                self.picco = max(self.picco, self.mb())
            time.sleep(0.005)

    def azzera(self):
        self.picco = self.mb()


def avvia_server():
    with contextlib.suppress(requests.RequestException):
        requests.get(URL + "/docs", timeout=1)
        raise SystemExit("La porta 8080 e' occupata: ferma server.py e riprova.")
    p = subprocess.Popen([sys.executable, "server.py"], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, "PYTHONUNBUFFERED": "1"})
    righe = queue.Queue()
    threading.Thread(target=lambda: [righe.put(r) for r in p.stdout], daemon=True).start()
    for _ in range(240):
        if p.poll() is not None:
            raise SystemExit("server.py si e' chiuso:\n" + "".join(list(righe.queue)))
        with contextlib.suppress(requests.RequestException):
            if requests.get(URL + "/docs", timeout=1).ok:
                return p, righe
        time.sleep(0.5)
    p.terminate()
    raise SystemExit("server.py non risponde sulla porta 8080.")


def tempo_server(righe):
    """Tempo della sola inferenza, letto dalla stampa di server.py."""
    fine = ora() + 5
    while ora() < fine:
        with contextlib.suppress(queue.Empty):
            m = re.search(r"Inferenza completata in ([\d.]+)", righe.get(timeout=0.5))
            if m:
                return float(m.group(1)) * 1000
    return float("nan")


def invia(percorso, corpo):
    dati = json.dumps(corpo).encode()
    r = requests.post(URL + percorso, data=dati, headers={"Content-Type": "application/json"})
    r.raise_for_status()
    return r, len(dati)


def b64(x):
    return base64.b64encode(x).decode()


def sessione(X, mem, righe):
    r = {}
    cartella = tempfile.mkdtemp(prefix="fhe_keys_")
    try:
        r["ram_server_prima_mb"] = mem.mb()
        inizio = ora()

        def genera():
            c = FHEModelClient(path_dir=DEPLOY, key_dir=cartella)
            c.generate_private_and_evaluation_keys()
            return c
        fhe, r["fhe_keygen_ms"] = cronometra(genera)

        t = ora()
        g = requests.get(URL + "/api/v1/pqc/key")
        g.raise_for_status()
        d = g.json()
        with oqs.KeyEncapsulation(KEM) as kem:
            ct, segreto = kem.encap_secret(base64.b64decode(d["public_key_b64"]))
        invia("/api/v1/pqc/encapsulate", {"session_id": d["session_id"], "ciphertext_b64": b64(ct)})
        r["handshake_http_ms"] = (ora() - t) * 1000
        aes = AESGCM(segreto)

        def avvolgi(x):
            nonce = os.urandom(12)
            return nonce + aes.encrypt(nonce, x, None)

        ek, r["serializza_eval_keys_ms"] = cronometra(fhe.get_serialized_evaluation_keys)
        ek_aes, r["aes_eval_keys_ms"] = cronometra(avvolgi, ek)
        (_, r["eval_keys_http_byte"]), r["invio_eval_keys_ms"] = cronometra(
            lambda: invia("/api/v1/fhe/keys",
                          {"session_id": d["session_id"], "encrypted_eval_keys_b64": b64(ek_aes)}))
        r["ram_server_con_chiavi_mb"] = mem.mb()

        q, r["cifratura_fhe_ms"] = cronometra(fhe.quantize_encrypt_serialize, X)
        mem.azzera()
        (risp, r["input_http_byte"]), r["inferenza_http_ms"] = cronometra(
            lambda: invia("/api/v1/fhe/infer",
                          {"session_id": d["session_id"], "encrypted_fhe_data_b64": b64(avvolgi(q))}))
        r["ram_server_picco_mb"] = mem.picco
        r["inferenza_server_ms"] = tempo_server(righe)
        r["output_http_byte"] = len(risp.content)

        x = base64.b64decode(risp.json()["encrypted_result_b64"])
        esito = aes.decrypt(x[:12], x[12:], None)
        p, r["decifratura_fhe_ms"] = cronometra(fhe.deserialize_decrypt_dequantize, esito)
        r["totale_sessione_ms"] = (ora() - inizio) * 1000
        r.update(eval_keys_byte=len(ek), input_fhe_byte=len(q), output_fhe_byte=len(esito))
        r["predetto"] = int(np.argmax(p, axis=1)[0])
        r["prob_malware"] = float(np.ravel(p)[-1])
        return r
    finally:
        shutil.rmtree(cartella, ignore_errors=True)


def leggi_campioni():
    with open(os.path.join(DEPLOY, "selected_features.json")) as f:
        conf = json.load(f)
    with open(os.path.join(DEPLOY, "test_samples.csv"), newline="") as f:
        righe = list(csv.DictReader(f))
    X = np.array([[float(r[n]) for n in conf["features"]] for r in righe])
    return X, np.array([int(r["label"]) for r in righe]), conf


def parte_b(X, y, scarto, max_sessioni):
    n = len(X) if not max_sessioni else min(max_sessioni, len(X))
    # campioni alternati benigno/malware, cosi' anche una prova breve li copre entrambi
    ordine = [i for coppia in zip(np.where(y == 0)[0], np.where(y == 1)[0]) for i in coppia][:n]
    print(f"\n[B] Sessioni complete via HTTP ({n} sessioni, piu' {scarto} di riscaldamento)")
    p, righe = avvia_server()
    mem = Memoria(p.pid)
    riposo = mem.mb()
    tutte = []
    try:
        for j, i in enumerate(ordine[:1] * scarto + ordine):
            r = sessione(X[i:i + 1], mem, righe)
            r.update(campione=int(i), etichetta=int(y[i]), riscaldamento=int(j < scarto))
            tutte.append(r)
            print(f"\r  {j + 1}/{n + scarto}", end="", flush=True)
    finally:
        mem.attivo = False
        p.terminate()
        p.wait(10)
    print()
    with open("benchmark_sessioni.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tutte[0]))
        w.writeheader()
        w.writerows(tutte)
    buone = [r for r in tutte if not r["riscaldamento"]]
    ris = {"ram_server_a_riposo_mb": riposo}
    print(f"  RAM del server appena avviato: {riposo:.0f} MB")
    for k in buone[0]:
        if k.endswith(("_ms", "_mb", "_byte")):
            ris[k] = sintesi([r[k] for r in buone])
            stampa(k, ris[k], "")
    ris["corretti"] = sum(r["predetto"] == r["etichetta"] for r in buone)
    print(f"  classificati correttamente: {ris['corretti']}/{n}")
    return ris, {r["campione"]: (r["predetto"], r["prob_malware"]) for r in buone}


# ---------------------------------------------------------------- parte C
def addestra(dati, k, alberi, prof, bit):
    Xtr, ytr, Xte, yte, feat = dati
    sel = tm.classifica_feature(Xtr, ytr, alberi, prof)[:k]
    m = FheXGB(n_bits=bit, n_estimators=alberi, max_depth=prof)
    m.fit(Xtr[:, sel], ytr)
    return m, sel, [feat[i] for i in sel]


def parte_c(dati, args, X, y, conf, fhe):
    print("\n[C] Riferimento senza cifratura (stesso modello, in chiaro)")
    Xtr, ytr, Xte, yte, _ = dati
    m, sel, nomi = addestra(dati, args.k, args.n_estimators, args.max_depth, args.n_bits)
    if nomi != conf["features"] or args.n_bits != conf["n_bits"]:
        raise SystemExit("Il pacchetto in fhe_deployment ha una configurazione diversa da "
                         "quella richiesta: riesegui prima train_model.py.")
    fl = FloatXGB(n_estimators=args.n_estimators, max_depth=args.max_depth,
                  random_state=tm.SEED).fit(Xtr[:, sel], ytr)

    ris = {}
    for nome, mod in (("virgola_mobile", fl), ("quantizzato", m)):
        prev = mod.predict(Xte[:, sel])
        ris[f"metriche_{nome}"] = {
            **{a: float(b) for a, b in tm.metriche(yte, prev).items()},
            "falsi_positivi": int(((prev == 1) & (yte == 0)).sum()),
            "falsi_negativi": int(((prev == 0) & (yte == 1)).sum())}
        print(f"  {nome}: {ris[f'metriche_{nome}']}")
        t = [cronometra(mod.predict, X[i % len(X)][None])[1] for i in range(220)][20:]
        ris[f"predict_{nome}_ms"] = sintesi(t)
        stampa(f"una predizione, {nome}", ris[f"predict_{nome}_ms"])

    # Lo stesso servizio HTTP senza canale protetto e senza FHE
    import uvicorn
    from fastapi import FastAPI
    from pydantic import BaseModel

    class Vettore(BaseModel):
        feature: list

    app = FastAPI()

    @app.post("/infer")
    def infer(v: Vettore):
        return {"verdetto": m.predict_proba(np.array([v.feature], dtype=float)).tolist()}

    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8081, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    tempi = []
    for i in range(220):
        corpo = json.dumps({"feature": X[i % len(X)].tolist()}).encode()
        r, t = cronometra(lambda: requests.post(
            URL_CHIARO + "/infer", data=corpo, headers={"Content-Type": "application/json"}))
        r.raise_for_status()
        tempi.append(t)
    srv.should_exit = True
    th.join(5)
    ris["servizio_http_in_chiaro_ms"] = sintesi(tempi[20:])
    ris["dimensioni_byte"] = {"richiesta": len(corpo), "risposta": len(r.content)}
    stampa("servizio HTTP in chiaro", ris["servizio_http_in_chiaro_ms"])
    print("  dimensioni (byte):", ris["dimensioni_byte"])

    if fhe:
        chiaro = m.predict_proba(X)
        uguali = sum(int(np.argmax(chiaro[i])) == c for i, (c, _) in fhe.items())
        scarto = max(abs(chiaro[i][1] - pr) for i, (_, pr) in fhe.items())
        ris["fhe_contro_chiaro"] = {"classi_uguali": uguali, "su": len(fhe),
                                    "scarto_massimo_probabilita": float(scarto)}
        print("  FHE contro quantizzato in chiaro:", ris["fhe_contro_chiaro"])
    return ris


# ---------------------------------------------------------------- parte D
CONFIGURAZIONI = [(10, 10, 3), (20, 10, 3), (30, 10, 3), (52, 10, 3),  # k
                  (10, 40, 3),                                          # alberi
                  (10, 10, 5), (20, 10, 5)]                             # profondita'


def parte_d(dati, bit, prove, configurazioni):
    print(f"\n[D] Altre configurazioni ({prove} inferenze FHE ciascuna, piu' 1 scartata)")
    Xtr, ytr, Xte, yte, _ = dati
    meta = prove // 2
    idx = np.concatenate([np.where(yte == 0)[0][:meta], np.where(yte == 1)[0][:prove - meta]])
    righe = []
    for k, alberi, prof in configurazioni:
        m, sel, _ = addestra(dati, k, alberi, prof, bit)
        met = tm.metriche(yte, m.predict(Xte[:, sel]))
        _, comp = cronometra(m.compile, Xtr[:, sel])
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as kd:
            FHEModelDev(path_dir=d, model=m).save()
            c, s = FHEModelClient(path_dir=d, key_dir=kd), FHEModelServer(path_dir=d)
            _, kg = cronometra(c.generate_private_and_evaluation_keys)
            ek = c.get_serialized_evaluation_keys()
            tempi, ok = [], 0
            for j, i in enumerate([idx[0], *idx]):
                q = c.quantize_encrypt_serialize(Xte[i][sel][None])
                out, t = cronometra(s.run, q, ek)
                p = int(np.argmax(c.deserialize_decrypt_dequantize(out), axis=1)[0])
                if j:
                    tempi.append(t)
                    ok += p == int(m.predict(Xte[i][sel][None])[0])
        st = sintesi(tempi)
        righe.append({"k": k, "alberi": alberi, "profondita": prof, "n_bits": bit, **met,
                      "compilazione_s": comp / 1000, "keygen_ms": kg,
                      "inferenza_mediana_ms": st["mediana"], "inferenza_q1_ms": st["q1"],
                      "inferenza_q3_ms": st["q3"], "eval_keys_mb": len(ek) / 1e6,
                      "input_byte": len(q), "output_byte": len(out),
                      "fhe_uguale_chiaro": f"{ok}/{prove}"})
        r = righe[-1]
        print(f"  k={k:2d} alberi={alberi:2d} prof={prof}: {st['mediana']:7.0f} ms  "
              f"acc={r['accuracy']:.4f} rec={r['recall']:.4f} "
              f"eval keys={r['eval_keys_mb']:.1f} MB  FHE=chiaro {ok}/{prove}")
        with open("benchmark_configurazioni.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r))
            w.writeheader()
            w.writerows(righe)
    return righe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--parti", default="ABCD", help="es. AB per eseguire solo A e B")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n-bits", type=int, default=4)
    ap.add_argument("--n-estimators", type=int, default=10)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--ripetizioni-kem", type=int, default=1000)
    ap.add_argument("--riscaldamento", type=int, default=3)
    ap.add_argument("--sessioni", type=int, default=0, help="0 = tutti i campioni")
    ap.add_argument("--prove-config", type=int, default=10)
    ap.add_argument("--max-config", type=int, default=len(CONFIGURAZIONI))
    args = ap.parse_args()
    parti = args.parti.upper()

    ris = {"ambiente": {
        "data": time.strftime("%Y-%m-%d %H:%M"), "sistema": platform.platform(),
        "architettura": platform.machine(), "core_logici": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "python": platform.python_version(), "liboqs": oqs.oqs_version(),
        **{p: version(p) for p in ("concrete-ml", "concrete-python", "cryptography",
                                   "fastapi", "xgboost", "scikit-learn")}},
        "parametri": vars(args)}
    print(json.dumps(ris["ambiente"], indent=1))

    def salva():
        with open("benchmark_risultati.json", "w") as f:
            json.dump(ris, f, indent=2)

    if "A" in parti:
        ris["A_primitive"] = parte_a(args.ripetizioni_kem, 50)
        salva()
    fhe = {}
    X, y, conf = leggi_campioni()
    if "B" in parti:
        ris["B_sessioni"], fhe = parte_b(X, y, args.riscaldamento, args.sessioni)
        salva()
    if "C" in parti or "D" in parti:
        Xd, yd, gruppi, feat = tm.carica_dati(args.csv)
        tr, te = tm.dividi(Xd, yd, gruppi)
        dati = (Xd[tr], yd[tr], Xd[te], yd[te], feat)
        if "C" in parti:
            ris["C_in_chiaro"] = parte_c(dati, args, X, y, conf, fhe)
            salva()
        if "D" in parti:
            ris["D_configurazioni"] = parte_d(dati, args.n_bits, args.prove_config,
                                              CONFIGURAZIONI[:args.max_config])
            salva()
    print("\nFatto: benchmark_risultati.json, benchmark_sessioni.csv, benchmark_configurazioni.csv")


if __name__ == "__main__":
    main()
