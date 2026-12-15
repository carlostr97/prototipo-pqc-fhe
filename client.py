import argparse
import base64
import csv
import json
import os
import random
import shutil
import tempfile
import time

import numpy as np
import oqs
import requests
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from concrete.ml.deployment import FHEModelClient

# Configurazione
SERVER_URL = "http://localhost:8080"
KEM_ALGORITHM = "ML-KEM-768"
DEPLOY_DIR = "./fhe_deployment"
ETICHETTE = {0: "benigno", 1: "malware"}

# ========================================
# LAYER AES-GCM (Stessa classe del Server)
# ========================================

class AESTunnel:
    def __init__(self, key: bytes):
        self.aesgcm = AESGCM(key)

    def encrypt(self, data: bytes) -> bytes:
        nonce = os.urandom(12)
        ciphertext = self.aesgcm.encrypt(nonce, data, None)
        return nonce + ciphertext

    def decrypt(self, encrypted_data: bytes) -> bytes:
        nonce = encrypted_data[:12]
        ciphertext = encrypted_data[12:]
        return self.aesgcm.decrypt(nonce, ciphertext, None)

def safe_post(url, json_data):
    res = requests.post(url, json=json_data)
    if res.status_code != 200:
        print(f"\n❌ IL SERVER HA RIFIUTATO IL PACCHETTO (HTTP {res.status_code})")
        print(f"URL: {url}")
        print(f"Motivo esatto da FastAPI: {res.text}")
        exit(1) # Ferma lo script (il blocco finally cancella comunque le chiavi)
    return res

# ========================================
# CAMPIONE DI TEST (dati reali, non casuali)
# ========================================

def carica_campione(deploy_dir, etichetta, indice, seed):
    """Legge un campione da test_samples.csv, nell'ordine di feature scelto
    in addestramento (selected_features.json). Restituisce (X, label_vera)."""
    with open(os.path.join(deploy_dir, "selected_features.json")) as f:
        nomi = json.load(f)["features"]
    with open(os.path.join(deploy_dir, "test_samples.csv"), newline="") as f:
        righe = list(csv.DictReader(f))

    if etichetta != "any":
        voluta = "1" if etichetta == "malware" else "0"
        righe = [r for r in righe if r["label"] == voluta]
    if not righe:
        raise SystemExit(f"Nessun campione con etichetta '{etichetta}' in test_samples.csv")

    riga = righe[indice % len(righe)] if indice is not None else random.Random(seed).choice(righe)
    X = np.array([[float(riga[n]) for n in nomi]])
    return X, int(riga["label"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=["any", "benign", "malware"], default="any",
                    help="classe del campione da inviare")
    ap.add_argument("--index", type=int, default=None, help="posizione del campione (default: casuale)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("---- INIZIALIZZAZIONE CLIENT ---")
    # Chiavi FHE effimere: una cartella nuova e temporanea per ogni sessione.
    # La chiave segreta e le evaluation keys vengono generate qui e la cartella
    # viene cancellata al termine (anche in caso di errore, grazie a finally).
    key_dir = tempfile.mkdtemp(prefix="fhe_keys_")
    try:
        t0 = time.perf_counter()
        fhe_client = FHEModelClient(path_dir=DEPLOY_DIR, key_dir=key_dir)
        fhe_client.generate_private_and_evaluation_keys()
        print(f"Chiavi FHE generate in {time.perf_counter() - t0:.4f} sec")

        # ======================================
        # FASE 1: PQC HANDSHAKE
        # ======================================

        print("\n[1] Avvio Handshake PQC....")
        print(f"{oqs.get_enabled_kem_mechanisms()}")

        t0 = time.perf_counter()
        t0_generate_key = time.perf_counter()
        res_get = requests.get(f"{SERVER_URL}/api/v1/pqc/key")
        if res_get.status_code != 200:
            print(f"Errore GET: {res_get.text}"); return

        print(f"Richiesta chiave pubblica: (andata e ritorno) {time.perf_counter() - t0_generate_key:.4f} sec")
        t0_encapsulating = time.perf_counter()

        res_data = res_get.json()
        session_id = res_data["session_id"]

        with oqs.KeyEncapsulation(KEM_ALGORITHM) as kem:
            ciphertext, shared_secret = kem.encap_secret(base64.b64decode(res_data['public_key_b64']))

        print(f"Incapsulamento terminato in {time.perf_counter() - t0_encapsulating:.4f} sec")

        t0_decapsulating_server = time.perf_counter()
        safe_post(f"{SERVER_URL}/api/v1/pqc/encapsulate", json_data={
            "session_id": session_id,
            "ciphertext_b64": base64.b64encode(ciphertext).decode("utf-8")
        })
        print(f"Invio capsula e decapsulamento: (andata e ritorno) {time.perf_counter() - t0_decapsulating_server:.4f} sec")

        print(f"Tunnel stabilito in {time.perf_counter() - t0:.4f} sec")
        tunnel = AESTunnel(shared_secret)

        # ======================================
        # FASE 2: INVIO EVALUATION KEYS
        # ======================================
        print("\n[2] Invio Evaluation Keys FHE al Server....")
        eval_keys = fhe_client.get_serialized_evaluation_keys()
        print(f"Dimensione evaluation keys serializzate: {len(eval_keys) / 1e6:.1f} MB")
        safe_post(f"{SERVER_URL}/api/v1/fhe/keys", json_data={
            "session_id": session_id,
            "encrypted_eval_keys_b64": base64.b64encode(tunnel.encrypt(eval_keys)).decode('utf-8')
        })

        # ======================================
        # FASE 3: CIFRATURA FEATURE E INFERENZA
        # ======================================
        print("\n[3] Selezione campione reale e cifratura FHE...")

        # Campione di test del dataset CIC-MalMem-2022 (non usato in addestramento)
        X_sample, label_vera = carica_campione(DEPLOY_DIR, args.label, args.index, args.seed)
        print(f"Campione con {X_sample.shape[1]} feature; etichetta reale: {ETICHETTE[label_vera]}")

        t0 = time.perf_counter()
        fhe_encrypted_data = fhe_client.quantize_encrypt_serialize(X_sample)
        print(f"Cifratura FHE locale completata in {time.perf_counter() - t0:.4f} sec")

        print("\n[4] Invio al Server per inferenza cieca...")
        res_infer = safe_post(f"{SERVER_URL}/api/v1/fhe/infer", json_data={
            "session_id": session_id,
            "encrypted_fhe_data_b64": base64.b64encode(tunnel.encrypt(fhe_encrypted_data)).decode('utf-8')
        })

        # ======================================
        # FASE 4: DECIFRATURA RISULTATO
        # ======================================
        print("\n[5] Decifratura del risultato restituito dal Server...")
        t0 = time.perf_counter()
        secure_response = tunnel.decrypt(base64.b64decode(res_infer.json()["encrypted_result_b64"]))

        prediction = fhe_client.deserialize_decrypt_dequantize(secure_response)

        # La predizione restituita è un array di probabilità (es: [[prob_benigno, prob_malware]])
        classe_predetta = int(np.argmax(prediction, axis=1)[0])

        print(f"Decifratura FHE locale completata in {time.perf_counter() - t0:.4f} sec")
        print("\n"  + "="*50)
        print(f"TEST END-TO-END COMPLETATO CON SUCCESSO!")
        print(f"Il Server (senza mai veder i dati in chiaro) ha predetto: {ETICHETTE[classe_predetta]}")
        print(f"Etichetta reale: {ETICHETTE[label_vera]} -> "
              f"{'CORRETTO' if classe_predetta == label_vera else 'ERRORE DI CLASSIFICAZIONE'}")
        print("="*50)
    finally:
        shutil.rmtree(key_dir, ignore_errors=True)
        print(f"Cartella temporanea delle chiavi cancellata: {key_dir}")

if __name__ == '__main__':
    main()