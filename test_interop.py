"""Verifica di interoperabilita' ML-KEM-768 tra due implementazioni indipendenti:
liboqs (liboqs-python) e pyca/cryptography.

Se le due librerie seguono la stessa specifica (FIPS 203), un segreto incapsulato
con una deve essere decapsulato correttamente dall'altra, in entrambe le direzioni.

Uso:
    python test_interop.py            # 100 ripetizioni per direzione
    python test_interop.py --n 1000
"""
import argparse

import oqs
from cryptography.hazmat.primitives.asymmetric import mlkem

ALG = "ML-KEM-768"
PK_LEN, CT_LEN, SS_LEN = 1184, 1088, 32  # dimensioni attese per ML-KEM-768 (FIPS 203)


def direzione_a():
    """Chiavi e decapsulamento con liboqs, incapsulamento con cryptography.
    E' la stessa disposizione del prototipo: il server (liboqs) genera le chiavi."""
    with oqs.KeyEncapsulation(ALG) as server:
        pk = server.generate_keypair()
        ss_client, ct = mlkem.MLKEM768PublicKey.from_public_bytes(pk).encapsulate()
        ss_server = server.decap_secret(ct)
    assert (len(pk), len(ct), len(ss_client)) == (PK_LEN, CT_LEN, SS_LEN)
    return ss_client == ss_server


def direzione_b():
    """Chiavi e decapsulamento con cryptography, incapsulamento con liboqs."""
    sk = mlkem.MLKEM768PrivateKey.generate()
    pk = sk.public_key().public_bytes_raw()
    with oqs.KeyEncapsulation(ALG) as client:
        ct, ss_client = client.encap_secret(pk)
    ss_server = sk.decapsulate(ct)
    assert (len(pk), len(ct), len(ss_client)) == (PK_LEN, CT_LEN, SS_LEN)
    return ss_client == ss_server


def ciphertext_alterato():
    """Controllo negativo: un bit modificato nel ciphertext deve dare un segreto diverso.
    ML-KEM non solleva errori in questo caso (rifiuto implicito): restituisce un valore
    pseudocasuale che non coincide con il segreto dell'incapsulatore."""
    with oqs.KeyEncapsulation(ALG) as server:
        pk = server.generate_keypair()
        ss_client, ct = mlkem.MLKEM768PublicKey.from_public_bytes(pk).encapsulate()
        ct_alterato = bytes([ct[0] ^ 0x01]) + ct[1:]
        ss_server = server.decap_secret(ct_alterato)
    return ss_client != ss_server


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    n = ap.parse_args().n

    ok_a = sum(direzione_a() for _ in range(n))
    ok_b = sum(direzione_b() for _ in range(n))
    ok_neg = sum(ciphertext_alterato() for _ in range(n))

    print(f"liboqs {oqs.oqs_version()} / liboqs-python {oqs.oqs_python_version()}")
    print(f"Direzione A (chiavi liboqs, incapsulamento cryptography): {ok_a}/{n} segreti coincidenti")
    print(f"Direzione B (chiavi cryptography, incapsulamento liboqs): {ok_b}/{n} segreti coincidenti")
    print(f"Controllo negativo (ciphertext alterato):                 {ok_neg}/{n} segreti diversi")


if __name__ == "__main__":
    main()