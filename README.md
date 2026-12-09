# Sentiment Analysis MLOps

**Language / Lingua:** [English](#english) | [Italiano](#italiano)

<a id="english"></a>

# English

An MLOps project for monitoring online reputation through sentiment analysis
of English-language social media text.

Developed by **Matteo Casella** for the *MLOps and Machine Learning in
Production* module of the ProfessionAI AI Engineering program.

This README is available in English for an international audience and in
Italian for the course assessment. Code, comments, filenames, and technical
identifiers are in English for consistency across the project.

## Objective

The project builds an operational workflow around a pretrained sentiment
classifier. It exposes predictions through an API and demonstrates testing,
containerization, CI/CD, monitoring, and model evaluation and retraining.

The model classifies text as:

- `negative`
- `neutral`
- `positive`

The project is a local demonstration. It is not a continuously deployed
production service.

## Architecture

1. A client submits text to a FastAPI endpoint.
2. The API validates and preprocesses the text, then returns a prediction.
3. Prometheus collects service metrics, displayed in Grafana.
4. A Prometheus alert detects prolonged failures to scrape API metrics.
5. An Airflow DAG prepares a labeled dataset sample, evaluates the current
   model, trains a candidate, and evaluates the candidate.
6. GitHub Actions runs checks, builds the API image, and publishes it to
   GitHub Container Registry after successful checks.

## Model and dataset

The API uses the model specified in the project brief:

[cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)

The model is intended for English social media text. The application loads the
model and its tokenizer once at startup, using the fixed revision:

```text
3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7
```

The score returned by the API is a model output and does not guarantee that a
prediction is correct.

The orchestration demonstration uses the `sentiment` configuration of
[TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval), pinned to:

```text
b3a375baf0f409c77e6bc7aa35102b7b3534f8be
```

The workflow creates a training sample and a validation sample of 30 examples
each, balanced across the three classes. The sample is small and selected in
dataset order. Since the model is associated with the TweetEval benchmark,
these results do not demonstrate independent generalization.

## Project structure

```text
sentiment-analysis-mlops/
├── .github/workflows/       # GitHub Actions workflow
├── app/                     # FastAPI application and model inference
├── dags/                    # Airflow DAG
├── monitoring/              # Prometheus and Grafana configuration
├── scripts/                 # Dataset, evaluation and training scripts
├── tests/                   # Automated tests
├── .dockerignore
├── .flake8
├── .gitignore
├── compose.yaml
├── Dockerfile
├── README.md
├── requirements-training.txt
└── requirements.txt
```

Virtual environments, generated datasets, Airflow runtime files, and model
artifacts are excluded from Git.

## Setup

The following procedure was tested in a Linux GitHub Codespace using
Python 3.14.2.

Clone the repository:

```bash
git clone https://github.com/malleo98/sentiment-analysis-mlops.git
cd sentiment-analysis-mlops
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the CPU version of PyTorch first:

```bash
python -m pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Check the environment:

```bash
python -m pip check
```

For the dataset and retraining scripts, install the additional dependencies:

```bash
python -m pip install -r requirements-training.txt
```

## Run the API

From the repository root, with the virtual environment activated:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Wait for startup to finish. The first run downloads the model files from
Hugging Face; later runs can use the local cache.

In another terminal, check the service:

```bash
curl http://127.0.0.1:8000/health
```

Expected response after the model has loaded:

```json
{"status": "ok"}
```

Send a prediction request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The service was excellent."}'
```

The response contains the predicted label, its score, and the model revision.
FastAPI also provides interactive documentation at:

```text
http://127.0.0.1:8000/docs
```

In a Codespace, use the URL shown in the **Ports** tab.

### Input handling

- The JSON body must contain a `text` field.
- Empty and whitespace-only inputs are rejected.
- Input is limited to 2,000 characters.
- Mentions and URLs are normalized using the model card's preprocessing
  convention.
- Inputs exceeding 512 tokens, including special tokens, are rejected with
  HTTP 422 rather than silently truncated.

## Tests and code quality

From the repository root:

```bash
python -m pytest tests/ -v
```

```bash
python -m black --check app tests
```

```bash
python -m flake8 app tests
```

The test suite covers API contracts, validation, preprocessing, model behavior,
and metrics. Real-model tests require the model files in the local cache or
access to Hugging Face.

In the final clean-clone check, **15 tests passed**. The existing Hugging Face
cache may have been reused.

## Docker

Build the image:

```bash
docker build -t sentiment-analysis-api:local .
```

Start the container:

```bash
docker run -d \
  --name sentiment-api \
  -p 127.0.0.1:8002:8000 \
  sentiment-analysis-api:local
```

Inspect startup logs:

```bash
docker logs sentiment-api
```

Check the API:

```bash
curl http://127.0.0.1:8002/health
```

```bash
curl -X POST http://127.0.0.1:8002/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The service was excellent."}'
```

The image includes the pinned model files. Offline inference was tested using
`docker run --network none`. Including the model increases image size and
build time but avoids downloading it at container startup.

When finished:

```bash
docker stop sentiment-api
docker rm sentiment-api
```

The monitoring stack also uses host port `8002`; stop the standalone
container before starting the stack, or select a different host port.

## CI/CD

The GitHub Actions workflow in `.github/workflows/ci-cd.yml` runs tests,
formatting and linting checks, builds the Docker image, and checks its health
and prediction endpoints. On pushes to `main`, it publishes the image with a
commit-specific tag and a `latest` tag.

Public package:

```text
ghcr.io/malleo98/sentiment-analysis-mlops
```

Publishing an image makes it available for download; it does not deploy an
always-running application.

### Optional Hugging Face deployment

Deployment to Hugging Face Spaces was not implemented, to keep the project
within a no-cost setup. A possible extension would create a Docker Space,
configure its port, check the deployed endpoints, and update it from GitHub
Actions after successful checks. Credentials should be stored as secrets.

Account eligibility, costs, resource limits, and idle behavior would need to be
checked before activation.

## Monitoring and alerting

The Docker Compose stack contains the API, Prometheus, and Grafana.
Prometheus scrapes metrics every 15 seconds and stores them in a named volume
with a seven-day retention setting.

The provisioned dashboard displays:

- API scrape availability.
- Request rates by endpoint and status.
- Estimated request latency p95.
- Predicted sentiment classes.
- Average input text length.

Rates and percentile estimates can be imprecise at low request volumes.

Start the stack:

```bash
docker compose up -d
```

Check its status:

```bash
docker compose ps
```

Local addresses:

- API: `http://127.0.0.1:8002`
- Prometheus: `http://127.0.0.1:9090`
- Grafana: `http://127.0.0.1:3000`

In Codespaces, use the forwarded URLs in the **Ports** tab. Use the credentials
configured for the local Grafana instance. On a fresh default installation,
the initial credentials are `admin` / `admin`; change the password at first
login.

The Compose file references a specific published API image digest. Update the
digest when the stack needs to use a newer published image.

Stop the stack:

```bash
docker compose down
```

This command preserves the named volumes.

### Alert

The Prometheus-managed rule `SentimentApiUnavailable` fires after two
consecutive minutes of failed API metric scrapes. The threshold is a
demonstration choice intended to reduce sensitivity to brief interruptions;
a real service should choose one according to its availability objectives.

The rule was tested by stopping the API, observing the `pending` and `firing`
states, restarting the API, and confirming recovery.

The alert detects failed scrapes, which may be caused by the API, the metrics
endpoint, or connectivity. It does not measure prediction quality, and no
external notification destination is configured.

### Drift limitations

Changes in input length, language, vocabulary, or embeddings relative to a
reference dataset can suggest data drift. Changes in predicted classes may
also reflect a genuine change in user sentiment.

Investigating concept drift requires reliable labeled data over time and
comparisons using metrics such as macro-F1 and per-class scores. Automated
drift detection is not implemented.

## Airflow workflow

The DAG in `dags/sentiment_pipeline.py` runs four tasks:

1. Prepare separate training and validation samples.
2. Evaluate the current model on the validation sample.
3. Train a candidate model using the training sample.
4. Evaluate the candidate on the same validation sample and compare scores.

Airflow passes small results and file paths between tasks. Datasets, result
files, and candidate weights are stored under `artifacts/airflow-runs/`.

A manual DAG run completed all four tasks. The current model obtained
macro-F1 **0.8982** and the candidate **0.8251** on the 30-example validation
sample. The candidate was saved separately and did not replace the API model.

These results demonstrate the workflow; the sample is too small to support a
reliable production decision.

### Start Airflow

Airflow runs in a separate environment from the ML scripts. The project's
`.venv` must already contain the main and training dependencies.

From the repository root, create and activate the Airflow environment:

```bash
python -m venv .venv-airflow
source .venv-airflow/bin/activate
```

Install the version used in the demonstration:

```bash
python -m pip install "apache-airflow==3.4.0"
```

Configure local paths:

```bash
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__API__HOST=127.0.0.1
```

Start Airflow:

```bash
airflow standalone
```

Open `http://127.0.0.1:8080`, or the forwarded Codespace URL, and use the
credentials generated by the local Airflow installation. Open
`sentiment_pipeline` and select **Trigger DAG** to run it manually.

Stop Airflow with **Ctrl+C** in the terminal running it.

Airflow 3.4.0 installation, `pip check`, and DAG import were verified in a
separate clean virtual environment. The full DAG was executed in the original
Airflow environment.

### Schedule and limitations

The DAG is configured with `@weekly` and `catchup=False`. Airflow must be
running and the DAG unpaused for scheduled execution.

Each run prepares the same pinned demonstration dataset and trains a candidate.
The workflow does not collect new production comments, decide conditionally
whether to retrain, or automatically promote or deploy the candidate. Each
candidate consumes disk space.

## Current limitations and future work

- The model is intended for English social media text and can miss sarcasm,
  ambiguity, or different opinions about multiple entities.
- The evaluation uses small samples and does not establish independent
  generalization.
- The local monitoring stack has no external alert notifications or automated
  drift detection.
- The Airflow demonstration uses static public data and does not deploy
  candidate models.
- Future work could add representative labeled data, independent evaluation,
  artifact management, conditional retraining, and a persistent deployment.

## Author

Matteo Casella

---

<a id="italiano"></a>

# Italiano

Un progetto MLOps per monitorare la reputazione online attraverso la sentiment
analysis di testi social in lingua inglese.

Realizzato da **Matteo Casella** per il modulo *MLOps e Machine Learning in
Produzione* del percorso AI Engineering di ProfessionAI.

Il README è disponibile in inglese per un pubblico internazionale e in
italiano per la valutazione del corso. Codice, commenti, nomi dei file e
identificatori tecnici sono in inglese per mantenere coerenza nel progetto.

## Obiettivo

Il progetto costruisce un flusso operativo attorno a un classificatore di
sentiment pre-addestrato. Espone le previsioni tramite API e dimostra test,
containerizzazione, CI/CD, monitoraggio, valutazione e riaddestramento.

Il modello classifica un testo come:

- `negative`
- `neutral`
- `positive`

Il progetto è una dimostrazione locale; non è un servizio di produzione
distribuito e sempre attivo.

## Architettura

1. Un client invia un testo a un endpoint FastAPI.
2. L'API valida e preprocessa il testo, poi restituisce una previsione.
3. Prometheus raccoglie le metriche del servizio, visualizzate in Grafana.
4. Un alert Prometheus rileva il fallimento prolungato della raccolta delle
   metriche dell'API.
5. Un DAG Airflow prepara un campione etichettato, valuta il modello attuale,
   addestra un candidato e lo valuta.
6. GitHub Actions esegue i controlli, costruisce l'immagine dell'API e, se
   hanno successo, la pubblica su GitHub Container Registry.

## Modello e dataset

L'API usa il modello indicato nella consegna:

[cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)

Il modello è pensato per testi social in inglese. L'applicazione carica
modello e tokenizer una sola volta all'avvio, usando la revisione fissata:

```text
3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7
```

Il punteggio restituito è un output del modello e non garantisce la correttezza
della previsione.

La dimostrazione di orchestrazione usa la configurazione `sentiment` di
[TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval), fissata
alla revisione:

```text
b3a375baf0f409c77e6bc7aa35102b7b3534f8be
```

Il workflow crea un campione di training e uno di validazione, ciascuno di
30 esempi bilanciati tra le tre classi. Il campione è piccolo e selezionato
nell'ordine del dataset. Poiché il modello è legato al benchmark TweetEval,
questi risultati non dimostrano una generalizzazione indipendente.

## Struttura del progetto

```text
sentiment-analysis-mlops/
├── .github/workflows/       # Workflow GitHub Actions
├── app/                     # Applicazione FastAPI e inferenza
├── dags/                    # DAG Airflow
├── monitoring/              # Configurazione Prometheus e Grafana
├── scripts/                 # Script per dati, valutazione e training
├── tests/                   # Test automatici
├── .dockerignore
├── .flake8
├── .gitignore
├── compose.yaml
├── Dockerfile
├── README.md
├── requirements-training.txt
└── requirements.txt
```

Gli ambienti virtuali, i dataset generati, i file locali di Airflow e gli
artefatti del modello sono esclusi da Git.

## Configurazione

La procedura seguente è stata verificata in un GitHub Codespace Linux con
Python 3.14.2.

Clonare la repository:

```bash
git clone https://github.com/malleo98/sentiment-analysis-mlops.git
cd sentiment-analysis-mlops
```

Creare e attivare un ambiente virtuale:

```bash
python -m venv .venv
source .venv/bin/activate
```

Installare prima la versione CPU di PyTorch:

```bash
python -m pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
```

Installare le dipendenze del progetto:

```bash
python -m pip install -r requirements.txt
```

Controllare l'ambiente:

```bash
python -m pip check
```

Per gli script di preparazione dati e retraining, installare anche:

```bash
python -m pip install -r requirements-training.txt
```

## Avvio dell'API

Dalla cartella principale della repository, con l'ambiente virtuale attivo:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Attendere il completamento dell'avvio. Al primo utilizzo i file del modello
vengono scaricati da Hugging Face; negli avvii successivi può essere usata la
cache locale.

In un altro terminale, verificare il servizio:

```bash
curl http://127.0.0.1:8000/health
```

Risposta attesa dopo il caricamento del modello:

```json
{"status": "ok"}
```

Inviare una richiesta di previsione:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The service was excellent."}'
```

La risposta contiene la classe prevista, il relativo punteggio e la revisione
del modello. FastAPI fornisce anche la documentazione interattiva:

```text
http://127.0.0.1:8000/docs
```

In un Codespace usare l'URL mostrato nella scheda **Porte**.

### Gestione degli input

- Il corpo JSON deve contenere il campo `text`.
- Sono rifiutati testi vuoti o composti soltanto da spazi.
- L'input è limitato a 2.000 caratteri.
- Menzioni e URL sono normalizzati secondo la convenzione di preprocessing
  della scheda del modello.
- Gli input oltre 512 token, inclusi quelli speciali, sono rifiutati con
  HTTP 422 anziché essere troncati silenziosamente.

## Test e qualità del codice

Dalla cartella principale della repository:

```bash
python -m pytest tests/ -v
```

```bash
python -m black --check app tests
```

```bash
python -m flake8 app tests
```

La suite copre contratto API, validazione, preprocessing, comportamento del
modello e metriche. I test con il modello reale richiedono i file nella cache
locale oppure l'accesso a Hugging Face.

Nella verifica finale da clone pulito sono passati **15 test**. Potrebbe essere
stata riutilizzata la cache Hugging Face già presente.

## Docker

Costruire l'immagine:

```bash
docker build -t sentiment-analysis-api:local .
```

Avviare il container:

```bash
docker run -d \
  --name sentiment-api \
  -p 127.0.0.1:8002:8000 \
  sentiment-analysis-api:local
```

Controllare i log di avvio:

```bash
docker logs sentiment-api
```

Verificare l'API:

```bash
curl http://127.0.0.1:8002/health
```

```bash
curl -X POST http://127.0.0.1:8002/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The service was excellent."}'
```

L'immagine contiene i file del modello fissati alla revisione scelta.
L'inferenza offline è stata verificata con `docker run --network none`.
Includere il modello aumenta dimensione e tempo di build, ma evita di
scaricarlo all'avvio del container.

Al termine:

```bash
docker stop sentiment-api
docker rm sentiment-api
```

Anche lo stack di monitoraggio usa la porta host `8002`: fermare il container
singolo prima di avviare lo stack oppure scegliere un'altra porta host.

## CI/CD

Il workflow GitHub Actions in `.github/workflows/ci-cd.yml` esegue test,
controlli di formattazione e linting, costruisce l'immagine Docker e verifica
gli endpoint di health e previsione. Ai push su `main` pubblica l'immagine con
un tag legato al commit e il tag `latest`.

Package pubblico:

```text
ghcr.io/malleo98/sentiment-analysis-mlops
```

La pubblicazione rende l'immagine scaricabile; non distribuisce da sola
un'applicazione sempre in esecuzione.

### Deploy opzionale su Hugging Face

Il deploy su Hugging Face Spaces non è stato implementato, per mantenere il
progetto in una configurazione senza costi. Una possibile estensione potrebbe
creare un Docker Space, configurare la porta, verificare gli endpoint e
aggiornare lo Space da GitHub Actions dopo il successo dei controlli. Le
credenziali dovrebbero essere conservate come secret.

Prima dell'attivazione andrebbero verificati disponibilità per l'account,
costi, limiti delle risorse e comportamento durante l'inattività.

## Monitoraggio e alert

Lo stack Docker Compose comprende API, Prometheus e Grafana. Prometheus
raccoglie le metriche ogni 15 secondi e le conserva in un volume con una
retention configurata di sette giorni.

La dashboard predisposta mostra:

- Disponibilità dello scrape dell'API.
- Frequenza delle richieste per endpoint e stato.
- Latenza p95 stimata.
- Classi di sentiment previste.
- Lunghezza media dei testi in ingresso.

Con poche richieste, frequenze e percentili stimati possono essere imprecisi.

Avviare lo stack:

```bash
docker compose up -d
```

Controllare lo stato:

```bash
docker compose ps
```

Indirizzi locali:

- API: `http://127.0.0.1:8002`
- Prometheus: `http://127.0.0.1:9090`
- Grafana: `http://127.0.0.1:3000`

In Codespaces usare gli URL inoltrati nella scheda **Porte**. Usare le
credenziali configurate per l'istanza locale di Grafana. In una nuova
installazione predefinita le credenziali iniziali sono `admin` / `admin`;
cambiare la password al primo accesso.

Il file Compose fa riferimento a un digest specifico dell'immagine API
pubblicata. Aggiornare il digest quando lo stack deve usare una nuova immagine.

Fermare lo stack:

```bash
docker compose down
```

Il comando conserva i volumi nominati.

### Alert

La regola Prometheus `SentimentApiUnavailable` entra in stato `firing` dopo
due minuti consecutivi di raccolta fallita delle metriche dell'API. La soglia
è dimostrativa e serve a ridurre la sensibilità alle brevi interruzioni; un
servizio reale dovrebbe sceglierla in base ai propri obiettivi di disponibilità.

La regola è stata verificata fermando l'API, osservando gli stati `pending` e
`firing`, riavviando l'API e confermando il recupero.

L'alert rileva uno scrape fallito, potenzialmente dovuto ad API, endpoint
delle metriche o rete. Non misura la qualità delle previsioni e non è
configurata una destinazione di notifica esterna.

### Limiti nel monitoraggio del drift

Variazioni nella lunghezza, lingua, vocabolario o negli embedding dei testi
rispetto a un dataset di riferimento possono suggerire data drift. Cambiamenti
nelle classi previste potrebbero anche riflettere una reale variazione
dell'opinione degli utenti.

Per indagare il concept drift servono dati etichettati affidabili nel tempo e
confronti con metriche come macro-F1 e risultati per classe. Non è implementato
un rilevamento automatico del drift.

## Workflow Airflow

Il DAG in `dags/sentiment_pipeline.py` esegue quattro task:

1. Preparazione di campioni separati per training e validazione.
2. Valutazione del modello attuale sul campione di validazione.
3. Addestramento di un candidato usando il campione di training.
4. Valutazione del candidato sullo stesso campione di validazione e confronto
   dei risultati.

Airflow passa tra i task risultati di piccole dimensioni e percorsi dei file.
Dataset, file di risultato e pesi del candidato sono salvati sotto
`artifacts/airflow-runs/`.

Un'esecuzione manuale del DAG ha completato tutti e quattro i task. Il modello
attuale ha ottenuto macro-F1 **0,8982** e il candidato **0,8251** sui
30 esempi di validazione. Il candidato è stato salvato separatamente e non ha
sostituito il modello dell'API.

I risultati dimostrano il funzionamento del workflow; il campione è troppo
piccolo per sostenere una decisione affidabile di produzione.

### Avvio di Airflow

Airflow usa un ambiente separato dagli script ML. La `.venv` del progetto
deve già contenere le dipendenze principali e quelle per il training.

Dalla cartella principale creare e attivare l'ambiente Airflow:

```bash
python -m venv .venv-airflow
source .venv-airflow/bin/activate
```

Installare la versione usata nella dimostrazione:

```bash
python -m pip install "apache-airflow==3.4.0"
```

Configurare i percorsi locali:

```bash
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__API__HOST=127.0.0.1
```

Avviare Airflow:

```bash
airflow standalone
```

Aprire `http://127.0.0.1:8080`, oppure l'URL inoltrato dal Codespace, e usare
le credenziali generate dall'installazione locale. Aprire `sentiment_pipeline`
e selezionare **Trigger DAG** per avviare una prova manuale.

Fermare Airflow con **Ctrl+C** nel terminale in cui è in esecuzione.

L'installazione di Airflow 3.4.0, `pip check` e l'importazione del DAG sono
stati verificati in un ambiente virtuale pulito separato. L'intero DAG è stato
eseguito nell'ambiente Airflow originale.

### Pianificazione e limiti

Il DAG è configurato con `@weekly` e `catchup=False`. Airflow deve essere in
funzione e il DAG non deve essere in pausa per l'esecuzione pianificata.

Ogni run prepara lo stesso dataset dimostrativo fissato e addestra un
candidato. Il workflow non raccoglie nuovi commenti di produzione, non decide
in modo condizionale se riaddestrare e non promuove o distribuisce
automaticamente il candidato. Ogni candidato occupa spazio su disco.

## Limiti attuali e sviluppi futuri

- Il modello è pensato per testi social in inglese e può interpretare male
  sarcasmo, ambiguità o opinioni diverse su più soggetti.
- La valutazione usa campioni piccoli e non dimostra generalizzazione
  indipendente.
- Lo stack locale non include notifiche esterne o rilevamento automatico del
  drift.
- La dimostrazione Airflow usa dati pubblici statici e non distribuisce
  modelli candidati.
- Tra gli sviluppi futuri: dati etichettati rappresentativi, valutazione
  indipendente, gestione degli artefatti, retraining condizionale e un
  deployment persistente.

## Autore

Matteo Casella