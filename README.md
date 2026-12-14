# Sentiment Analysis MLOps

**Language / Lingua:** [English](#english) | [Italiano](#italiano)

<a id="english"></a>

# English

An MLOps project for monitoring a company's online reputation by analyzing
sentiment in English-language social media comments.

Developed by **Matteo Casella** for the *MLOps and Machine Learning in
Production* module of the ProfessionAI AI Engineering program.

I wrote the Italian version of this README for the course assessment and
the English version for my international portfolio. I used English for
the code, comments, and filenames to keep terminology consistent throughout
the project.

## Objective

To reduce the need for manual review, the service classifies each comment
submitted to the API as `negative`, `neutral`, or `positive`. Users of the
service are responsible for collecting comments from social media.

This local demo shows how to test the API, reproduce the environment with
Docker, monitor requests, and periodically compare the current model with
a retrained version.

## Architecture

Each of the four processes has its own trigger.

| Process | Trigger | What happens |
| --- | --- | --- |
| Prediction | A client submits text to `POST /predict` | FastAPI validates the input and returns the predicted class, score, and model version. |
| Monitoring | Every 15 seconds while the services are running | Prometheus collects API metrics and evaluates the alert rule. Grafana displays the collected data. |
| Evaluation and retraining | Weekly or on demand | Airflow prepares the TweetEval data, evaluates the current model, trains a candidate, and compares the results. |
| CI/CD | Each push or pull request | GitHub Actions runs checks, then builds and tests the Docker image. It publishes the image only for pushes to `main` that pass all checks. |

## Model and dataset

The API uses [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest),
the model specified in the project brief for analyzing English social media
text. At startup, the application loads the model and tokenizer once.
The tokenizer splits text into units called *tokens*.

To load the same files on every run, `app/model.py` pins the model and
tokenizer to a specific Hugging Face commit.

```text
3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7
```

For each text, the `softmax` function converts the model's raw outputs
into three scores between 0 and 1 that sum to 1. The API returns the
highest-scoring class (`label`) and its value (`score`). A score of 0.97
means the model strongly favors that class, but the prediction can still
be wrong.

The scripts use [TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval)
to retrain and compare models. The `sentiment` configuration selects tweets
already labeled as negative, neutral, or positive. The scripts also pin
the dataset to a specific version.

```text
b3a375baf0f409c77e6bc7aa35102b7b3534f8be
```

The `scripts/prepare_dataset.py` script reads the training (`train`) and
validation (`validation`) splits separately. For each split, it takes the
first 10 valid texts per class in dataset order. This yields **30 training
examples and 30 validation examples**.

The model's authors already used TweetEval to fine-tune the model for
sentiment analysis. Comparing the models on these 30 validation tweets
helps verify the workflow. Assessing performance on customer comments
would require independent data representative of the company's customers.

## Project structure

```text
sentiment-analysis-mlops/
├── .github/workflows/       # GitHub Actions workflow
├── app/                     # FastAPI application and inference
├── dags/                    # Airflow DAG
├── monitoring/              # Prometheus and Grafana configuration
├── scripts/                 # Data preparation, evaluation, and training scripts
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

The `.gitignore` file excludes virtual environments, generated samples,
local Airflow data, and candidate models from version control.

## Setup

I verified the setup in a Linux GitHub Codespace running Python 3.14.2.
The container examples also require Docker and Docker Compose.

Clone the repository and open the project directory.

```bash
git clone https://github.com/malleo98/sentiment-analysis-mlops.git
cd sentiment-analysis-mlops
```

Create and activate the virtual environment for the API and machine learning
scripts.

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the CPU build of PyTorch.

```bash
python -m pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
```

Install the main project dependencies.

```bash
python -m pip install -r requirements.txt
```

Check that the installed dependencies are compatible.

```bash
python -m pip check
```

For data preparation, model evaluation, and retraining, install the
additional dependencies in the same `.venv` environment.

```bash
python -m pip install -r requirements-training.txt
```

## Run the API

With `.venv` active, start the server from the project root.

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The application downloads the model files from Hugging Face on first
startup. Subsequent runs can reuse the local files.

Wait for the model to load, then check the service from a second terminal.

```bash
curl http://127.0.0.1:8000/health
```

Once the model is ready, the API returns this response.

```json
{"status": "ok"}
```

Submit a sample comment.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The service was excellent."}'
```

In the test run, the model classified the comment as `positive` with a
`score` of approximately 0.97. The `model_revision` field identifies the
version of the model that produced the prediction.

FastAPI provides interactive documentation at the following address.

```text
http://127.0.0.1:8000/docs
```

In GitHub Codespaces, open the forwarded URL for port `8000` from the
**Ports** tab and append `/docs` to the path.

### Input handling

- The request body must be a JSON object with a `text` field.
- The text can contain up to 2,000 characters. The API trims leading and
  trailing whitespace and rejects empty strings or strings containing only
  spaces, tabs, or line breaks.
- Before classification, the service replaces mentions such as `@matteo`
  with `@user` and URLs such as `https://example.com` with `http`. This
  gives the model a consistent placeholder for each type of input.
- The tokenizer can split a single word into multiple tokens. The limit
  of 512 tokens includes the special tokens added by the tokenizer. If
  the input exceeds this limit, the API returns HTTP `422` and reports
  the token count. This prevents the model from classifying only part
  of the text.

## Tests and code quality

With `.venv` active, run the tests from the project root.

```bash
python -m pytest tests/ -v
```

The API and metrics tests use a simulated model. They check response
fields, HTTP status codes, invalid input handling, and metric updates.
Other tests cover text preprocessing and predictions from the real model.

**All 15 tests passed** in a fresh clone of the repository. The tests
that use the real model may have reused files from the Hugging Face cache.
If those files are missing, the tests need internet access to download them.

Check formatting with Black.

```bash
python -m black --check app tests
```

Check for errors and style violations with Flake8.

```bash
python -m flake8 app tests
```

## Docker

Build the image from the project root.

```bash
docker build -t sentiment-analysis-api:local .
```

The image includes the pinned model and tokenizer files. This increases
build time and image size but allows the container to run predictions
offline. I verified offline inference by disabling network access with
`docker run --network none`.

Start the container. Local port `8002` forwards requests to port `8000`
inside the container.

```bash
docker run -d \
  --name sentiment-api \
  -p 127.0.0.1:8002:8000 \
  sentiment-analysis-api:local
```

Check the startup logs.

```bash
docker logs sentiment-api
```

Once the model is ready, check the API and submit a sample comment.

```bash
curl http://127.0.0.1:8002/health
```

```bash
curl -X POST http://127.0.0.1:8002/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The service was excellent."}'
```

Stop and remove the container before starting the monitoring stack.
Docker Compose also uses local port `8002`.

```bash
docker stop sentiment-api
docker rm sentiment-api
```

## CI/CD

The workflow in `.github/workflows/ci-cd.yml` has two stages.

1. **Code checks.** GitHub Actions checks formatting with Black, runs
   Flake8, and executes the test suite with pytest.
2. **Image verification and publication.** If the first stage succeeds,
   GitHub Actions builds the Docker image, starts a container, and checks
   `/health` and `/predict`. For pushes to `main` that also pass these
   checks, it publishes the image to GitHub Container Registry with two
   tags, the commit ID and `latest`.

To pull the image, use the following name.

```text
ghcr.io/malleo98/sentiment-analysis-mlops
```

GitHub Container Registry hosts the image. To make the API available,
start a container from that image and keep it running.

### Optional deployment to Hugging Face

To avoid potential hosting costs, I used Hugging Face for the model and
dataset without creating a Space. A future extension could use GitHub
Actions to update a Docker Space after the tests pass, with credentials
stored in GitHub Actions secrets. Before enabling deployment, I would
check costs, available resources, and when idle Spaces go to sleep.

## Monitoring and alerting

Docker Compose starts the API, Prometheus, and Grafana. Prometheus
scrapes `/metrics` every 15 seconds and stores the data in a Docker volume
with a seven-day retention period. Grafana uses this data to update the
five panels on the **Sentiment Analysis - Overview** dashboard.

| Panel | How to read it |
| --- | --- |
| **API availability** | `1` means Prometheus successfully collected the API metrics on its last attempt. `0` means the attempt failed. |
| **Requests by status** | Average requests per second over the last 5 minutes, grouped by endpoint and HTTP status code. For example, you can distinguish successful requests (`200`) from those rejected for invalid input (`422`). |
| **Request latency p95** | Estimated time within which 95% of requests completed over the last 5 minutes, calculated separately for each endpoint. A p95 of 2 seconds means roughly 5% of requests took longer. |
| **Predictions by sentiment** | Estimated number of negative, neutral, and positive predictions over the time range selected in Grafana. |
| **Average input length** | Average character count of texts successfully classified over the last 5 minutes. Rejected inputs are excluded. |

When traffic is low, a single slow response can have a large effect on
p95. Counts by class can include decimals because Prometheus estimates
how much each counter increased over the selected time range.

Start all three services from the project root.

```bash
docker compose up -d
```

Check the status of the containers.

```bash
docker compose ps
```

| Service | Local address |
| --- | --- |
| API | `http://127.0.0.1:8002` |
| Prometheus | `http://127.0.0.1:9090` |
| Grafana | `http://127.0.0.1:3000` |

In Codespaces, open the forwarded URLs from the **Ports** tab. On a
fresh Grafana installation with default settings, use `admin` for both
the username and password, then change the password after signing in.

To populate the dashboard, send a few requests to `/predict` on port
`8002` and wait for Prometheus to collect the new data.

The **digest** in `compose.yaml` identifies the image by its content.
It starts with `sha256:`. Even if the `latest` tag changes, Compose
continues to use the same image as long as the digest stays the same.

When finished, stop the services and remove the containers.

```bash
docker compose down
```

The Prometheus and Grafana volumes retain their data for the next startup.

### Alert

The `SentimentApiUnavailable` rule fires if Prometheus cannot scrape
`/metrics` for **two consecutive minutes**. This delay prevents brief
interruptions from triggering an alert.

During the test, the alert entered the `pending` state after I stopped
the API. Two minutes later, it switched to `firing`. Once I restarted
the API and Prometheus resumed collecting metrics, the alert returned
to `inactive`.

The problem could lie with the API, the `/metrics` endpoint, or the
network. Even when metric collection succeeds, `/predict` can return
errors or misclassify text. The alert is visible in Prometheus and
Grafana. No external notifications are configured.

### Drift monitoring limitations

*Data drift* refers to changes in the characteristics of incoming texts.
For example, users might start writing long reviews instead of short
comments. An increase in negative predictions could also reflect a
genuine decline in customer sentiment.

*Concept drift* refers to changes in the relationship between a text
and the sentiment it expresses. For example, people might start using
a familiar compliment sarcastically. Investigating this would require
texts labeled at different points in time and comparisons of macro-F1
and per-class results. The dashboard can highlight changes worth
investigating, but it does not detect drift automatically.

## Airflow workflow

The DAG in `dags/sentiment_pipeline.py` defines four tasks that run in
sequence.

1. `prepare_data` prepares the training and validation samples.
2. `evaluate_current` evaluates the model version used by the API on
   the 30 validation texts.
3. `train_candidate` creates a candidate from the original model. It
   fine-tunes only the classification head on the CPU, leaving all other
   model weights unchanged.
4. `evaluate_candidate` evaluates the candidate on the same 30 validation
   texts and compares the two results.

Airflow tasks use XCom to share file paths and values such as the model
score. Each run saves its samples, results, and candidate weights in a
separate directory under `artifacts/airflow-runs/`.

All four tasks completed successfully in the manual run. **Macro-F1**
is the average of the F1 scores for the three classes, with each class
weighted equally. Higher scores indicate better performance.

| Model | Macro-F1 on the 30 validation texts |
| --- | ---: |
| Current model | 0.8982 |
| Retrained candidate | 0.8251 |

The candidate scored lower on this sample. With only 30 validation
examples, a few errors can substantially change the result. Choosing a
model for the company would require a larger evaluation.

### Run Airflow

Airflow runs in a separate environment. It executes the scripts using
the Python interpreter in the project's `.venv`, which must contain both
the main dependencies and those in `requirements-training.txt`. The API,
Prometheus, and Grafana can remain stopped during this test.

In a new terminal, create and activate the Airflow environment from the
project root.

```bash
python -m venv .venv-airflow
source .venv-airflow/bin/activate
```

Install the version used in the demo.

```bash
python -m pip install "apache-airflow==3.4.0"
```

Set the environment variables in the terminal where you will start
Airflow. Repeat this step whenever you open a new terminal.

```bash
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__API__HOST=127.0.0.1
```

Start Airflow.

```bash
airflow standalone
```

Open `http://127.0.0.1:8080` or the forwarded URL in your Codespace.
Sign in with the credentials generated by the local installation, open
`sentiment_pipeline`, and select **Trigger DAG** to start a manual run.
The `evaluate_candidate` log shows both scores.

Press **Ctrl+C** in the terminal running Airflow to stop it.

I ran the full DAG in the original Airflow environment. In a second,
fresh virtual environment, I verified that Airflow 3.4.0 installed
successfully, checked dependency compatibility with `pip check`, and
confirmed that the DAG imported correctly.

### Scheduling and limitations

The DAG runs weekly (`@weekly`). Scheduled runs require Airflow to be
running and the DAG to be unpaused. With `catchup=False`, Airflow does
not schedule a separate run for every missed interval.

Each run uses the same TweetEval samples and trains a candidate regardless
of model scores or alerts. Texts submitted to the API are excluded from
training. Each candidate takes up disk space and stays separate from the
model used by the API, even if the candidate scores higher.

## Current limitations and future work

- **Language and context.** Sarcasm, ambiguity, and opinions about multiple
  subjects can make it difficult to assign a single label to a comment.
- **Evaluation.** To assess performance on new data, I could collect
  and label real customer comments. A portion of those comments should be
  reserved for final evaluation and excluded from training and model
  selection.
- **Monitoring.** Future work could include external notifications and
  periodic comparisons against a reference sample.
- **Model management.** I would need criteria for deciding when to
  retrain, which candidates to keep, and when to update the service on
  a continuously running server.

## Author

Matteo Casella

---

<a id="italiano"></a>

# Italiano

Progetto MLOps per monitorare la reputazione online di un'azienda attraverso
l'analisi del sentiment nei commenti in inglese pubblicati sui social.

Realizzato da **Matteo Casella** per il modulo *MLOps e Machine Learning in
Produzione* del percorso AI Engineering di ProfessionAI.

La versione italiana del README è destinata alla valutazione del corso.
Quella inglese è pensata per il mio portfolio internazionale. Ho mantenuto
in inglese il codice, i commenti e i nomi dei file per usare la stessa
terminologia in tutto il progetto.

## Obiettivo

Per ridurre il lavoro di lettura manuale, il servizio classifica ogni
commento inviato all'API come `negative`, `neutral` o `positive`.
La raccolta dei commenti dai social resta a carico di chi usa il servizio.

Il progetto mostra come testare l'API, riprodurre l'ambiente con Docker,
monitorare le richieste e confrontare periodicamente il modello in uso
con una versione riaddestrata. La dimostrazione si esegue in locale.

## Architettura

I quattro processi si avviano in momenti diversi.

| Processo | Quando si avvia | Che cosa succede |
| --- | --- | --- |
| Previsione | Un client invia un testo a `POST /predict` | FastAPI verifica il testo e restituisce la classe prevista, il punteggio e la versione del modello. |
| Monitoraggio | Ogni 15 secondi, con i servizi attivi | Prometheus legge le metriche dell'API e valuta la regola di allerta. Grafana visualizza i dati raccolti. |
| Valutazione e riaddestramento | Ogni settimana o su avvio manuale | Airflow prepara i dati di TweetEval, valuta il modello in uso, addestra un candidato e confronta i risultati. |
| CI/CD | A ogni push o pull request | GitHub Actions esegue i controlli, costruisce e verifica l'immagine Docker. La pubblica soltanto per i push su `main` che superano i controlli. |

## Modello e dataset

L'API usa [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest),
il modello indicato nella consegna per l'analisi di testi social in inglese.
All'avvio, l'applicazione carica una sola volta il modello e il tokenizer,
che suddivide il testo in unità chiamate *token*.

Per ottenere gli stessi file a ogni esecuzione, `app/model.py` specifica
la versione esatta del modello e del tokenizer tramite l'identificativo
del commit su Hugging Face.

```text
3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7
```

Per ogni testo, la funzione `softmax` trasforma i valori prodotti dal
modello in tre punteggi tra 0 e 1, con somma pari a 1. L'API restituisce
la classe con il punteggio più alto (`label`) e il relativo valore (`score`).
Uno score di 0,97 indica una forte preferenza per quella classe, ma il
modello può comunque sbagliare.

Per il riaddestramento e il confronto tra modelli, gli script usano
[TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval).
La configurazione `sentiment` seleziona i tweet già classificati come
negativi, neutri o positivi. Anche per il dataset è stata fissata una
versione precisa.

```text
b3a375baf0f409c77e6bc7aa35102b7b3534f8be
```

Lo script `scripts/prepare_dataset.py` legge separatamente i dati di
addestramento (`train`) e di validazione (`validation`). Da ciascun gruppo
prende, nell'ordine in cui compaiono, i primi 10 testi validi per classe.
Si ottengono così **30 testi per l'addestramento e 30 per la validazione**.

Gli autori del modello hanno già usato TweetEval per adattarlo all'analisi
del sentiment. Il confronto su questi 30 tweet è utile per provare la
procedura. Per stimare l'affidabilità del modello sui commenti dei clienti
servirebbero dati indipendenti e rappresentativi dell'azienda.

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

Il file `.gitignore` esclude gli ambienti virtuali, i campioni generati,
i dati locali di Airflow e i modelli candidati.

## Configurazione

Ambiente verificato in GitHub Codespaces su Linux con Python 3.14.2.
Per le prove con i container servono Docker e Docker Compose.

Clonare la repository e aprire la cartella del progetto.

```bash
git clone https://github.com/malleo98/sentiment-analysis-mlops.git
cd sentiment-analysis-mlops
```

Creare e attivare l'ambiente virtuale per l'API e gli script di machine learning.

```bash
python -m venv .venv
source .venv/bin/activate
```

Installare la versione di PyTorch per CPU.

```bash
python -m pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
```

Installare le dipendenze principali.

```bash
python -m pip install -r requirements.txt
```

Verificare che le dipendenze installate siano compatibili tra loro.

```bash
python -m pip check
```

Per preparare i dati, valutare i modelli ed eseguire il riaddestramento,
installare anche le dipendenze aggiuntive nella stessa `.venv`.

```bash
python -m pip install -r requirements-training.txt
```

## Avvio dell'API

Dalla cartella principale del progetto, con l'ambiente `.venv` attivo, avviare il server.

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Al primo avvio, l'applicazione scarica i file del modello da Hugging Face.
Agli avvii successivi può riutilizzare i file già presenti sul computer.

Attendere la fine del caricamento e verificare lo stato del servizio
da un secondo terminale.

```bash
curl http://127.0.0.1:8000/health
```

Quando il modello è pronto, l'API restituisce questa risposta.

```json
{"status": "ok"}
```

Inviare un commento di prova.

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The service was excellent."}'
```

Nella prova eseguita, il modello ha classificato il commento come
`positive` con uno `score` di circa 0,97. Il campo `model_revision`
identifica la versione del modello che ha prodotto la previsione.

La documentazione interattiva di FastAPI è disponibile all'indirizzo seguente.

```text
http://127.0.0.1:8000/docs
```

In GitHub Codespaces, aprire l'URL della porta `8000` dalla scheda
**Porte** e aggiungere `/docs` al percorso.

### Gestione degli input

- Il corpo della richiesta deve essere un oggetto JSON con il campo `text`.
- Il testo può contenere al massimo 2.000 caratteri. L'API elimina gli spazi
  all'inizio e alla fine e rifiuta i testi vuoti o composti solo da spazi,
  tabulazioni o ritorni a capo.
- Prima della classificazione, le menzioni come `@matteo` diventano `@user`
  e gli indirizzi come `https://example.com` diventano `http`. Il modello
  riceve così lo stesso segnaposto per utenti e indirizzi diversi.
- Il tokenizer può suddividere una parola in più token. Il limite di 512
  token comprende anche quelli speciali aggiunti dal tokenizer. Se il testo
  supera il limite, l'API restituisce HTTP `422` e segnala quanti token ha
  contato. In questo modo evita di classificare solo una parte del testo.

## Test e qualità del codice

Dalla cartella principale del progetto, con l'ambiente `.venv` attivo, eseguire i test.

```bash
python -m pytest tests/ -v
```

I test dell'API e delle metriche usano un modello simulato. Verificano
i campi delle risposte, i codici HTTP, la gestione degli input non validi
e l'aggiornamento delle metriche. Altri test controllano la preparazione
dei testi e le previsioni del modello reale.

Dopo aver clonato di nuovo la repository, **tutti e 15 i test sono stati
superati**. I test del modello reale potrebbero aver riutilizzato i file
nella cache di Hugging Face. Senza questi file serve una connessione
per scaricarli.

Verificare la formattazione con Black.

```bash
python -m black --check app tests
```

Cercare errori e violazioni delle regole di stile con Flake8.

```bash
python -m flake8 app tests
```

## Docker

Costruire l'immagine dalla cartella principale del progetto.

```bash
docker build -t sentiment-analysis-api:local .
```

L'immagine include il modello e il tokenizer nella versione scelta.
La build richiede più tempo e spazio, ma il container può eseguire le
previsioni offline. La prova è stata effettuata con la rete disabilitata
tramite `docker run --network none`.

Avviare il container. La porta locale `8002` inoltra le richieste alla
porta `8000` del container.

```bash
docker run -d \
  --name sentiment-api \
  -p 127.0.0.1:8002:8000 \
  sentiment-analysis-api:local
```

Controllare i messaggi di avvio.

```bash
docker logs sentiment-api
```

Quando il modello è pronto, verificare lo stato dell'API e inviare
un commento di prova.

```bash
curl http://127.0.0.1:8002/health
```

```bash
curl -X POST http://127.0.0.1:8002/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The service was excellent."}'
```

Fermare e rimuovere il container prima di avviare il monitoraggio.
Anche Docker Compose usa la porta locale `8002`.

```bash
docker stop sentiment-api
docker rm sentiment-api
```

## CI/CD

Il workflow in `.github/workflows/ci-cd.yml` comprende due fasi.

1. **Controlli sul codice.** GitHub Actions verifica la formattazione
   con Black, analizza il codice con Flake8 ed esegue i test con pytest.
2. **Verifica e pubblicazione dell'immagine.** Se la prima fase ha successo,
   GitHub Actions costruisce l'immagine Docker, avvia un container e verifica
   `/health` e `/predict`. Per i push su `main` che superano anche queste
   verifiche, pubblica l'immagine su GitHub Container Registry con due tag,
   l'identificativo del commit e `latest`.

Per scaricare l'immagine si può usare questo nome.

```text
ghcr.io/malleo98/sentiment-analysis-mlops
```

GitHub Container Registry ospita l'immagine. Per rendere accessibile
l'API occorre avviare il container e mantenerlo in esecuzione.

### Deploy opzionale su Hugging Face

Per evitare possibili costi di hosting ho usato Hugging Face per il modello
e il dataset, senza attivare uno Space. In futuro GitHub Actions potrebbe
aggiornare uno Space Docker dopo i test, con le credenziali salvate nei
secret di GitHub. Prima andrebbero verificati costi, risorse disponibili
e condizioni di sospensione per inattività.

## Monitoraggio e alert

Docker Compose avvia l'API, Prometheus e Grafana. Prometheus legge
`/metrics` ogni 15 secondi e conserva i dati in un volume Docker per
sette giorni. Grafana usa questi dati per aggiornare i cinque pannelli
della dashboard **Sentiment Analysis - Overview**.

| Pannello | Come leggere il dato |
| --- | --- |
| **API availability** | `1` indica che Prometheus è riuscito a leggere le metriche all'ultimo tentativo. `0` indica che la lettura è fallita. |
| **Requests by status** | Numero medio di richieste al secondo negli ultimi 5 minuti, suddiviso per endpoint e codice HTTP. Si possono distinguere, ad esempio, le richieste accettate (`200`) da quelle rifiutate per input non valido (`422`). |
| **Request latency p95** | Tempo entro cui si è concluso circa il 95% delle richieste negli ultimi 5 minuti, stimato per ciascun endpoint. Un p95 di 2 secondi indica che circa il 5% delle richieste ha impiegato più tempo. |
| **Predictions by sentiment** | Numero stimato di previsioni negative, neutre e positive nell'intervallo selezionato in Grafana. |
| **Average input length** | Numero medio di caratteri dei testi classificati con successo negli ultimi 5 minuti. I testi rifiutati sono esclusi. |

Con poche richieste, una singola risposta lenta può incidere molto sul
p95. I conteggi per classe possono mostrare decimali perché Prometheus
stima la variazione dei contatori nell'intervallo selezionato.

Avviare i tre servizi dalla cartella principale del progetto.

```bash
docker compose up -d
```

Verificare lo stato dei container.

```bash
docker compose ps
```

| Servizio | Indirizzo locale |
| --- | --- |
| API | `http://127.0.0.1:8002` |
| Prometheus | `http://127.0.0.1:9090` |
| Grafana | `http://127.0.0.1:3000` |

In Codespaces, aprire gli URL inoltrati dalla scheda **Porte**. Al primo
accesso a una nuova installazione predefinita di Grafana, usare `admin`
come nome utente e password, quindi cambiare la password.

Per popolare la dashboard, inviare alcune richieste a `/predict` sulla
porta `8002` e attendere che Prometheus raccolga i nuovi dati.

Il **digest** in `compose.yaml` è l'identificativo dell'immagine, calcolato
a partire dal suo contenuto. Inizia con `sha256:`. Anche se il tag `latest`
cambia, Compose usa sempre la stessa immagine finché si mantiene quel digest.

Al termine, fermare i servizi e rimuovere i container.

```bash
docker compose down
```

I volumi di Prometheus e Grafana conservano i dati per l'avvio successivo.

### Alert

La regola `SentimentApiUnavailable` scatta se Prometheus non riesce a
leggere `/metrics` per **due minuti consecutivi**. Questa attesa evita
allarmi per brevi interruzioni.

Durante la prova, dopo l'arresto dell'API, la regola è entrata
in `pending` e due minuti dopo è passata a `firing`. Dopo il riavvio
dell'API e la ripresa della raccolta, è tornata a `inactive`.

Il problema può dipendere dall'API, da `/metrics` o dalla rete.
Anche quando la raccolta funziona, `/predict` può restituire errori o
classificare male i testi. L'allarme è visibile in Prometheus e Grafana.
Non sono configurate notifiche esterne.

### Limiti nel monitoraggio del drift

Il *data drift* riguarda le caratteristiche dei testi ricevuti. Per esempio,
gli utenti potrebbero iniziare a scrivere recensioni lunghe al posto di
commenti brevi. Un aumento delle previsioni negative potrebbe anche
riflettere un reale peggioramento delle opinioni degli utenti.

Il *concept drift* riguarda il rapporto tra il testo e il sentiment che
esprime. Un complimento potrebbe diventare un modo per fare sarcasmo.
Per indagare servirebbero testi etichettati in periodi diversi e confronti
della macro-F1 e dei risultati per classe. La dashboard offre indizi,
ma non rileva automaticamente il drift.

## Workflow Airflow

Il DAG in `dags/sentiment_pipeline.py` definisce quattro attività da
eseguire in ordine.

1. `prepare_data` prepara i campioni di addestramento e validazione.
2. `evaluate_current` valuta la versione del modello usata dall'API sui
   30 testi di validazione.
3. `train_candidate` crea un candidato a partire dal modello originale.
   Riaddestra sulla CPU solo la parte finale che assegna la classe al
   testo, lasciando invariati gli altri pesi.
4. `evaluate_candidate` valuta il candidato sugli stessi 30 testi di
   validazione e confronta i due risultati.

XCom è il meccanismo con cui i task di Airflow si scambiano i percorsi
dei file e valori come il punteggio del modello. Ogni esecuzione salva
i campioni, i risultati e i pesi del candidato in una propria cartella in
`artifacts/airflow-runs/`.

Nella prova manuale tutti e quattro i task sono terminati correttamente.
La **macro-F1** è la media dei punteggi F1 delle tre classi, ciascuna con
lo stesso peso. Un valore più alto indica un risultato migliore.

| Modello | Macro-F1 sui 30 testi di validazione |
| --- | ---: |
| Modello in uso | 0,8982 |
| Candidato dopo il riaddestramento | 0,8251 |

Il candidato ha ottenuto un punteggio inferiore sul campione. Con soli
30 esempi di validazione, pochi errori possono cambiare sensibilmente
il risultato. Prima di scegliere quale modello usare per l'azienda
servirebbe una prova più ampia.

### Avvio di Airflow

Airflow usa un ambiente separato. Per eseguire gli script richiama
l'interprete Python della `.venv` del progetto, che deve contenere
le dipendenze principali e quelle di `requirements-training.txt`.
Per questa prova non occorre avviare l'API, Prometheus o Grafana.

In un nuovo terminale, dalla cartella principale del progetto, creare
e attivare l'ambiente di Airflow.

```bash
python -m venv .venv-airflow
source .venv-airflow/bin/activate
```

Installare la versione usata nella dimostrazione.

```bash
python -m pip install "apache-airflow==3.4.0"
```

Impostare le variabili d'ambiente nel terminale da cui si avvierà Airflow.
Ripetere questo passaggio se si apre un nuovo terminale.

```bash
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__API__HOST=127.0.0.1
```

Avviare Airflow.

```bash
airflow standalone
```

Aprire `http://127.0.0.1:8080` oppure l'URL inoltrato dal Codespace.
Accedere con le credenziali generate dall'installazione locale, aprire
`sentiment_pipeline` e selezionare **Trigger DAG** per avviare una prova
manuale. Il log di `evaluate_candidate` mostra entrambi i punteggi.

Fermare Airflow con **Ctrl+C** nel terminale in cui è in esecuzione.

Ho eseguito il DAG completo nell'ambiente Airflow originale. In un secondo
ambiente virtuale appena creato ho verificato l'installazione di Airflow
3.4.0, la compatibilità delle dipendenze con `pip check` e l'importazione
del DAG.

### Pianificazione e limiti

Il DAG è programmato ogni settimana (`@weekly`). Airflow deve essere in
funzione e il DAG attivo. Con `catchup=False` Airflow evita di recuperare
in blocco tutte le esecuzioni arretrate.

Ogni esecuzione usa gli stessi campioni di TweetEval e addestra un candidato
indipendentemente dai punteggi e dagli alert. I testi inviati all'API non
entrano nell'addestramento. Ogni candidato occupa spazio su disco e rimane
separato dal modello dell'API, anche se ottiene un punteggio migliore.

## Limiti attuali e sviluppi futuri

- **Lingua e contesto.** Sarcasmo, ambiguità e opinioni su più soggetti
  possono rendere difficile assegnare una sola classe a un commento.
- **Valutazione.** Per verificare le prestazioni su nuovi dati, si
  potrebbero raccogliere commenti reali ed etichettarli. Una parte andrebbe
  riservata alla verifica finale, senza usarla per addestrare o scegliere
  il modello.
- **Monitoraggio.** Si potrebbero aggiungere notifiche esterne e confronti
  periodici con un campione di riferimento.
- **Gestione dei modelli.** Servirebbero criteri per decidere quando
  riaddestrare il modello, quali candidati conservare e quando aggiornare
  il servizio su un server sempre attivo.

## Autore

Matteo Casella
