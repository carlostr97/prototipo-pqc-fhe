from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import oqs
import base64
import uuid
import os
import time
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from concrete.ml.deployment import FHEModelServer

app = FastAPI(title="PQC-FHE Hybrid Server")
KEM_ALGORITHM = "ML-KEM-768"


# =======================
# GESTIONE DELLA MEMORIA
# =======================
# Mappa: session_id -> {"kem_context", "aes_key", "eval_keys"}

SESSIONS = {}

# ======================================
# AVVIO: Caricamento del Circuito FHE
# ======================================
print(" Caricamento del circuito FHE in memoria....")
fhe_server = FHEModelServer(path_dir="./fhe_deployment")
print("Server FHE pronto all'uso!")

# ===========================
# SCHEMA DEI DATI (Pydantic)
# ===========================
class PublicKeyReponse(BaseModel):
    session_id: str
    public_key_b64: str

class EncapsulateRequest(BaseModel):
    session_id: str
    ciphertext_b64: str

class FHEKeyRequest(BaseModel):
    session_id: str
    encrypted_eval_keys_b64: str

class FHEInferRequest(BaseModel):
    session_id: str
    encrypted_fhe_data_b64: str


# =============================================
# LAYER AES-GCM (L'infrastruttura del tunnel)
# =============================================

class AESTunnel:
    """ Helper per cifrare/decrifrare i payload enormi in Concrete ML usando il segreto PQC """

    def __init__(self, key: bytes):
        # AES-256 richiede una chiave di esattamente 32 bytes.
        # ML-KEM-768 genera chiavi da 32 bytes. Perfetto
        self.aesgcm = AESGCM(key)

    def encrypt(self, data: bytes) -> bytes:
        nonce = os.urandom(12) # GCM richiede un nonce unico di 12 bytes per ogni cifratura
        ciphertext = self.aesgcm.encrypt(nonce, data, None)
        return nonce + ciphertext # Prependiamo il nonce, servirà al destinatario

    def decrypt(self, encrypted_data: bytes) -> bytes:
        nonce = encrypted_data[:12]
        ciphertext = encrypted_data[12:]
        return self.aesgcm.decrypt(nonce, ciphertext, None)



# =================================================
# ENDPOINT 1: Il Client chiede la Chiave Pubblica
# =================================================
@app.get("/api/v1/pqc/key", response_model=PublicKeyReponse)
def get_pqc_key():

    session_id = str(uuid.uuid4())

    server_kem = oqs.KeyEncapsulation(KEM_ALGORITHM)
    public_key = server_kem.generate_keypair()

    # Salviamo in cache la chiave privata associata a questa sessione
    SESSIONS[session_id] = {"kem_context" : server_kem}

    return PublicKeyReponse(
        session_id=session_id,
        public_key_b64=base64.b64encode(public_key).decode("utf-8")
    )

# =================================================
# ENDPOINT 2: Il Client invia la capsula
# =================================================
@app.post("/api/v1/pqc/encapsulate")
def receive_capsule(req: EncapsulateRequest):
    if req.session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Sessione non trovata o scaduta")

    server_kem = SESSIONS[req.session_id]["kem_context"]

    try:
        ciphertext = base64.b64decode(req.ciphertext_b64)
        shared_secret = server_kem.decap_secret(ciphertext)
    except Exception as e:
        raise HTTPException(status_code=400, detail="Decapsulamento fallito")

    # Ora il server ha la chiave simmetrica
    # La salviamo in sessione e cancelliamo la chiave privata PQC
    SESSIONS[req.session_id]['aes_key'] = shared_secret

    # Libera il contesto liboqs che contiene la chiave privata ML-KEM non più necessaria
    server_kem.free()
    del SESSIONS[req.session_id]['kem_context']

    return {"status" : "success", "message" : "Tunnel PQC-AES stabilito con successo"}

# =================================================
# ENDPOINT 3: Ricezione Evaluation Keys FHE
# =================================================
@app.post("/api/v1/fhe/keys")
def receive_fhe_keys(req: FHEKeyRequest):
    if req.session_id not in SESSIONS or "aes_key" not in SESSIONS[req.session_id]:
        raise HTTPException(status_code=403, detail="Tunnel sicuro non stabilito")

    tunnel = AESTunnel(SESSIONS[req.session_id]["aes_key"])

    try:
        # 1. Estraiamo il pacchetto base64 e lo decifriamo con AES
        encrypted_aes_payload = base64.b64decode(req.encrypted_eval_keys_b64)
        serialized_eval_keys = tunnel.decrypt(encrypted_aes_payload)

        # 2. Salviamo le chiavi FHE decifrate nella RAM della sessione
        # In questo modo il Client non deve rimandare questi Megabyte a ogni inferenza
        SESSIONS[req.session_id]["eval_keys"] = serialized_eval_keys

        return {"status" : "success", "message" : f"Evaluation keys FHE ricevute e salvate in RAM ({len(serialized_eval_keys)} bytes)"}

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Errore di decifratura: {str(e)}")

# =================================================
# ENDPOINT 4: Inferenza Malware (Blind Inference)
# =================================================
@app.post("/api/v1/fhe/infer")
def infer_malware(req: FHEInferRequest):
    if req.session_id not in SESSIONS or "eval_keys" not in SESSIONS[req.session_id]:
        raise HTTPException(status_code=403, detail="Evaluation keys mancanti")

    tunnel = AESTunnel(SESSIONS[req.session_id]["aes_key"])

    try:
        # 1. Decifriamo il tunnel AES per ottenere l'array FHE
        encrypted_aes_payload = base64.b64decode(req.encrypted_fhe_data_b64)
        fhe_encrypted_data = tunnel.decrypt(encrypted_aes_payload)

        # 2. ESECUZIONE CONCRETE ML (Blind Inference)
        print("\n[Server] Dati ricevuti. Esecuzione inferenza cieca in corso...")
        start_time = time.perf_counter()

        # Inferenza FHE reale: il server valuta il circuito sul ciphertext con le evaluation keys della sessione
        fhe_result = fhe_server.run(fhe_encrypted_data, SESSIONS[req.session_id]['eval_keys'])

        execution_time = time.perf_counter() - start_time
        print(f"[Server] Inferenza completata in {execution_time:.4f} secondi!")

        # 3. Cifriamo il risultato FHE dentro un nuovo pacchetto AES da restituire
        secure_response = tunnel.encrypt(fhe_result)

        del SESSIONS[req.session_id]

        return {
            "status" : "success",
            "encrypted_result_b64": base64.b64encode(secure_response).decode('utf-8')
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Errore durante l'inferenza: {str(e)}")

if __name__ == '__main__':
    import uvicorn

    #Avvio server su port 8080
    uvicorn.run(app, host='0.0.0.0', port=8080)