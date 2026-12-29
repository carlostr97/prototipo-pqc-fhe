# Prototipo PQC-FHE per la Threat Intelligence

Proof of Concept della tesi magistrale "Progettazione e Analisi di un'Architettura Sicura per la Threat Intelligence: Integrazione di Scambio chiavi Post-Quantum e Machine Learning Omomorfico".

Un client (infrastruttura critica) chiede a un server (CSIRT) di classificare un campione come benigno o malware, senza rivelargli né le feature né il verdetto:

1. client e server stabiliscono un canale con **ML-KEM-768** (FIPS 203) e **AES-256-GCM**;
2. il client cifra le feature con **FHE** (schema TFHE, tramite Concrete ML);
3. il server esegue un modello XGBoost compilato in circuito omomorfo, senza mai vedere i dati in chiaro;
4. il client decifra il verdetto.

> **Attenzione.** È un prototipo dimostrativo a scopo di ricerca, **non destinato alla produzione**. Il server non è autenticato, il canale HTTP non è protetto da TLS e le sessioni non hanno scadenza né limiti. I limiti completi sono discussi nei §3.1 e §3.4 della tesi.


## Contenuto

|File                | Ruolo                      ||
|----------------|-------------------------------|-----------------------------|
|`train_model.py`|Fase offline: pulizia del dataset per campione, addestramento del modello quantizzato, compilazione FHE ed esportazione del pacchetto in `fhe_deployment/`
|`server.py`|Server FastAPI: handshake ML-KEM-768, tunnel AES-256-GCM, inferenza FHE
|`client.py`|Client: generazione delle chiavi FHE (nuove a ogni sessione), handshake, cifratura, invio e decifratura del verdetto
|`test_interop.py`|Test separato di interoperabilità ML-KEM-768 tra liboqs e OpenSSL (tramite cryptography)
|`requirements.txt`|Versioni delle librerie usate.


Il dataset e la cartella `fhe_deployment/` non sono inclusi: il primo va scaricato, la seconda si rigenera con train_model.py.

---



### Requisiti
- **Python 3.11** (Concrete ML 1.9.0 richiede Python dalla 3.8 alla 3.12; non funziona la 3.13)
- Ambiente di riferimento: macOS 27.3, Apple M1, 16GB di RAM

|Libreria                | Versione                      ||
|----------------|-------------------------------|-----------------------------|
|concrete-ml|1.9.0
|liboqs / liboqs-python|0.16.0 / 0.16.1-dev
|cryptography (con OpenSSL incorporato)|51.0.1 (OpenSSL 4.1.1)
|fastapi|0.165.2
|pydantic|2.14.4
|uvicorn|0.55.0
|requests|2.34.2
xgboost / scikit-learn / pandas|1.6.2 / 1.5.0 / 2.0.3

---


### Installazione
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**liboqs**. `liboqs-python` richiede la libreria C `liboqs` (versione 0.16.0). Per l'installazione seguire le istruzioni del repository ufficiale: https://github.com/open-quantum-safe/liboqs-python. La versione 0.16.1-dev usata nel prototipo è una versione di sviluppo installata dal repository GitHub.

Verifica rapida che ML-KEM-768 sia disponibile:
```bash
python -c "import oqs; print('ML-KEM-768' in oqs.get_enabled_kem_mechanisms())"
```

---

### Dataset

Il prototipo usa **CIC-MalMem-2022** (Canadian Institute for Cybersecurity, University of New Brunswick), nella copia pubblicata su Kaggle

- pagina ufficiale: https://www.unb.ca/cic/datasets/malmem-2022.html
- copia usata: https://www.kaggle.com/datasets/luccagodoy/obfuscated-malware-memory-2022-cic

Scaricare file `Obfuscated-MalMem2022.csv` e metterlo in `dataset/`.

---

### Esecuzione

Tutti i comandi vanno lanciati dalla cartella del progetto, con l'ambiente virtuale attivo.

#### 1. Addestramento, compilazione ed esportazione (offline, una volta sola)
```bash
python train_model.py \
  --csv dataset/Obfuscated-MalMem2022.csv \
  --k 10 --n-bits 4 --n-estimators 10 --max-depth 3 \
  --fhe-test 10 --export-dir ./fhe_deployment
```

Produce in `fhe_deployment/`:

- `client.zip` e `server.zip` (Pacchetto Concrete ML senza chiavi);
- `selected_features.json` (le 10 feature scelte e `n_bits`);
- `test_samples.csv` (25 campioni di test per classe, usati dal client)


Risultati attesi sul test set (modello quantizzato in chiaro): accuratezza 0,9977, recall 0,9963.
Con `--fhe-test 10` lo script esegue anche 10 inferenze FHE di prova (circa 0.9 s ciascuno) e verifica che coincidano con il modello in chiaro.

Per misurare l'effetto di `k` e `n_bits` sulle metriche:
```bash
python train_model.py --csv dataset/Obfuscated-MalMem2022.csv --sweep
```

#### 2. Avvio del server

In un terminale:
```bash
python server.py
```
Il server carica il circuito FHE e resta in ascolto su http://localhost:8080.

#### 3. Esecuzione del client
In un secondo terminale:
```bash
python client.py --label malware
python client.py --label benign
```
Opzioni: `--label any|benign|malware` (classe del campione), `--index N` (campione specifico), `--seed S` (scelta casuale riproducibile).

A ogni esecuzione il client genera chiavi FHE nuove in una cartella temporanea, cancellata al termine. L'esecuzione termina con il verdetto del server e il confronto con l'etichetta reale (`CORRETTO` o `ERRORE DI CLASSIFICAZIONE`)

#### 4. Test di interoperabilità ML-KEM-768
```bash
python test_interop.py
python test_interop.py --n 1000
```

Risultato atteso:
- chiavi liboqs, incapsulamento `cryptography`: 100/100 segreti coincidenti;
- chiavi `cryptography`, incapsulamento liboqs: 100/100 segreti coincidenti;
- ciphertext alterato: 100/100 segreti diversi (rifiuto implicito di ML-KEM)

È un controllo di coerenza tra due implementazioni indipendenti, non una prova di correttezza.

### 5. Misure e analisi (Capitolo 5 della tesi)
Richiedono il pacchetto in `fhe_deployment/` (passo 1). `server.py` non deve essere già in esecuzione: `benchmark.py` lo avvia da solo.


```bash
#Tempi, dimensione e memoria (§5.2 e §5.3)
python benchmark.py --csv dataset/Obfuscated-MalMem2022.csv

#Verifica incrociata sul solo training set (§5.4)
python verifica_incrociata.py --csv dataset/Obfuscated-MalMem2022.csv

#Malware distinti a cui appartengono i falsi negativi (§5.4)
python analisi_falsi_negativi.py --csv dataset/Obfuscated-MalMem2022.csv

#Controllo sugli identificativi troncati (§5.4)
python controllo_identificativi.py --csv dataset/Obfuscated-MalMem2022.csv
````


I file CSV e JSON nel repository sono i risultati riportati nella tesi.

---

### Limite noto: identificativi troncanti
Per 43 malware l'identificativo nel nome del file è troncato e `train_model.py` non lo riconosce: 40 di essi compaiono sia nel training sia nel test set. Il codice non è stato corretto, per mantenere riproducibili i risultati della tesi. `controllo_identificativi.py` mostra che, escludendo quei dump dal training, le metriche sul test set restano invariate.

`analisi_falsi_negativi.py` conta i malware con lo stesso metodo e ne riporta 626 nel test set: il numero corretto è 584.

---

### Uso dell'intelligenza artificiale
Il codice del prototipo (`server.py`, `client.py`, `train_model.py`, `test_interop.py`) è stato sviluppato dall'autore e modificato con l'assistenza di un modello linguistico (Claude, Anthropic). Gli script di misura e di analisi sono stati sviluppati con la stessa assistenza. Le misure sono state eseguite dall'autore.