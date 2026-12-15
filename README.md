# Conversational-RAG-Service

[![CI/CD](https://github.com/nouranwar/mini-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/nouranwar/mini-rag/actions/workflows/ci.yml)

A Retrieval-Augmented Generation (RAG) service built with **FastAPI**. Upload documents, index them, then ask questions and get answers grounded in your files, with citations, inside a conversation that remembers what was said before.

## Features 

- **Document ingestion:** upload TXT and PDF files (duplicates are detected by hash).
- **Chunking:** recursive character splitting, with configurable size and overlap.
- **Batch embeddings:** Cohere embeds up to 96 chunks per request instead of one call per chunk.
- **Vector search:** semantic search over a local **Qdrant** collection per project.
- **Grounded answers:** the model answers only from the retrieved documents and cites them as `[1]`, `[2]`. The prompt is kept under a token limit by dropping the least relevant chunks.
- **Conversation memory:** chat history is stored in MongoDB. A follow-up such as *"and how fast is it?"* is rewritten into a standalone question before retrieval.
- **Safe data handling:** re-processing a file saves the new chunks first and removes the old ones only afterwards (with rollback). A delete endpoint removes a file from the database, the chunks, the vectors and the disk.
- **Evaluation:** score the answers against a golden dataset with Cosine similarity and BERTScore.
- **CI/CD:** GitHub Actions runs the tests and publishes a Docker image to GitHub Container Registry.

## How it works

```mermaid
flowchart LR
    U[Upload TXT / PDF] --> P[Process: split into chunks]
    P --> M[(MongoDB: files, chunks, conversations)]
    P --> E[Embed in batches with Cohere]
    E --> Q[(Qdrant: one collection per project)]
    A[Question] --> R[Rewrite follow-up as a standalone question]
    R --> S[Vector search]
    Q --> S
    S --> G[Generate the answer with Cohere]
    M -. chat history .-> G
    G --> C[Answer + sources]
```

| Step | Endpoint | What it does |
|---|---|---|
| 1 | `POST /api/v1/data/upload/{project_id}` | Stores the file on disk and its record in MongoDB |
| 2 | `POST /api/v1/data/process/{project_id}` | Splits the files into chunks (MongoDB) |
| 3 | `POST /api/v1/embed/index/{project_id}` | Embeds the chunks and stores the vectors in Qdrant |
| 4 | `POST /api/v1/search/{project_id}` | Returns the most similar chunks |
| 4 | `POST /api/v1/generation/answer/{project_id}` | Answers one question (no memory) |
| 4 | `POST /api/v1/chat/{project_id}` | Answers inside a conversation (with memory) |

Other endpoints: `GET /api/v1/chat/{project_id}/{conversation_id}` (read a conversation), `DELETE /api/v1/chat/{project_id}/{conversation_id}` (delete it), `DELETE /api/v1/data/` (delete a file everywhere), `GET /api/v1/` (health). The interactive docs are at **http://localhost:8000/docs**.

## Tech stack

Python 3.12, FastAPI, MongoDB (Motor), Qdrant (local mode), Cohere (generation and embeddings), Docker, GitHub Actions.

## Quick start

You need a **Cohere API key** ([dashboard.cohere.com](https://dashboard.cohere.com)) and Docker. Clone the repository first:

```bash
git clone https://github.com/nouranwar/mini-rag.git
cd mini-rag
```

Then create the settings file and put your key in it:

```bash
cp src/.env.example src/.env      # Windows PowerShell: Copy-Item src\.env.example src\.env
# edit src/.env and set COHERE_API_KEY
```

### Option A: the prebuilt image (no Python needed)

The image is built and published by the CI/CD pipeline on every push to `main`.

```bash
docker pull ghcr.io/nouranwar/mini-rag:latest
```

If the pull is denied, the package is private: log in with a GitHub personal access token that has the `read:packages` scope (`docker login ghcr.io -u nouranwar`).

`docker/docker-compose.yml` starts MongoDB and the app together. Make sure the `app` service uses the image instead of building it:

```yaml
    app:
        #build: ..
        image: ghcr.io/nouranwar/mini-rag:latest
```

```bash
cd docker
docker compose up -d
```

Open **http://localhost:8000/docs**. Inside the compose network the app reaches MongoDB at `mongodb://mongodb:27017` (set by the compose file, so you do not change `MONGODB_URI` in `.env`).

Stop it with `docker compose down`. Uploaded files, vectors and logs are kept in the Docker volumes `assets` and `logs`; MongoDB data is kept in `docker/mongodb`.

**Only the image, with your own MongoDB** (for example MongoDB Atlas, or a MongoDB on your machine):

```bash
docker run -d --name mini-rag -p 8000:8000 \
  --env-file src/.env \
  -e MONGODB_URI="mongodb://host.docker.internal:27017" \
  -v minirag_assets:/app/assets -v minirag_logs:/app/logs \
  ghcr.io/nouranwar/mini-rag:latest
```

`host.docker.internal` reaches MongoDB running on your computer from Docker Desktop (Windows and macOS). On Linux add `--add-host=host.docker.internal:host-gateway`, or use the address of your database.

### Option B: from source (for development)

Requires Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

cd docker
docker compose up -d mongodb       # MongoDB only
cd ../src
uvicorn main:app --reload --port 8000
```

To run the app from your own build in compose, switch the two lines back: `build: ..` and comment out `image:`. Then `docker compose up -d --build`.

## Using the API

The easiest way is the Swagger UI at `/docs`. The same flow with `curl` (on Windows PowerShell use `curl.exe`, or the Swagger UI, because of quoting):

```bash
# 1. upload a file to a project (the project is created on first use)
curl -F "file=@report.pdf" http://localhost:8000/api/v1/data/upload/my_project

# 2. split every file of the project into chunks
curl -X POST http://localhost:8000/api/v1/data/process/my_project \
  -H "Content-Type: application/json" -d '{}'

# 3. embed the chunks and store the vectors
curl -X POST http://localhost:8000/api/v1/embed/index/my_project \
  -H "Content-Type: application/json" -d '{}'

# 4a. one question, no memory
curl -X POST http://localhost:8000/api/v1/generation/answer/my_project \
  -H "Content-Type: application/json" -d '{"text": "What is YOLO?"}'

# 4b. a conversation: the first call returns a conversation_id, send it back for follow-ups
curl -X POST http://localhost:8000/api/v1/chat/my_project \
  -H "Content-Type: application/json" -d '{"text": "What is YOLO?"}'

curl -X POST http://localhost:8000/api/v1/chat/my_project \
  -H "Content-Type: application/json" \
  -d '{"text": "and how fast is it?", "conversation_id": "<conversation_id>"}'
```

An answer looks like this (`standalone_question` is the rewritten follow-up, and is `null` on the first question):

```json
{
  "signal": "chat_success",
  "conversation_id": "…",
  "answer": "YOLO is a real-time object detector [1].",
  "sources": [{"index": 1, "file_name": "report.pdf", "page": 3, "score": 0.81, "snippet": "…"}],
  "standalone_question": null
}
```

Good to know:

- After uploading **new files**, run steps 2 and 3 again. Indexing only embeds the chunks that are not stored yet.
- `do_reset` is defined per endpoint. On `/data/process`, `true` re-processes the whole project; on `/embed/index`, `true` drops the vector collection and indexes everything again.
- To remove a file everywhere: `DELETE /api/v1/data/` with `{"project_id": "my_project", "file_id": "<id returned by upload>"}` (or `"file_name"` instead of `file_id`).

## Configuration

Settings are read from `src/.env` (see `src/.env.example`). The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `COHERE_API_KEY` | | Your Cohere key (required) |
| `MONGODB_URI`, `MONGODB_NAME` | `mongodb://localhost:27017`, `mini_rag` | MongoDB connection |
| `GENERATION_MODEL_ID`, `EMBEDDING_MODEL_ID` | see the file | Cohere models |
| `TEXT_CHUNK_SIZE`, `TEXT_CHUNK_OVERLAP` | `800`, `150` | Chunk size and overlap, in characters |
| `RETRIEVAL_TOP_K` | `5` | Chunks retrieved per question |
| `EMBEDDING_BATCH_SIZE` | `96` | Chunks per embedding request (Cohere accepts at most 96) |
| `default_input_max_tokens` | `8000` | Prompt token limit; the oldest history and the least relevant chunks are dropped first |
| `CHAT_HISTORY_MAX_MESSAGES` | `10` | Messages of history sent with a new question (`0` turns memory off) |
| `FILE_MAX_SIZE` | `10` | Largest upload, in MB |
| `LOG_LEVEL` | `INFO` | `DEBUG` also logs every embedding call and vector search |

Logs are written to the console and to `logs/app.log`. Question texts are never logged.

## Evaluation

Scores the generated answers against reference answers with **Cosine similarity** (Cohere embeddings) and **BERTScore**.

The golden dataset is a JSON file in `src/evaluation/GD/` (the folder must hold exactly one file; change the location with `EVAL_GOLDEN_DATASET` or `--dataset`):

```json
{"qa_pairs": [{"id": 1, "question": "What is generative AI?", "answer": "…"}]}
```

```bash
pip install -r requirements-eval.txt     # heavy: installs torch; not part of the Docker image
cd src
python -m evaluation.run --project-id my_project            # --limit 5 for a quick check
```

Stop the API first: the local Qdrant folder can be opened by one process at a time. The project must already be uploaded, processed and indexed in that same `src/assets` folder, so run it from a source setup (Option B). Data created inside the Docker container lives in the Docker volume, not in `src/assets`. A question that fails is counted separately and never as a score of 0. The report (mean, min and max per metric, plus every answer) is saved in `src/evaluation_reports/`.

## Tests and CI/CD

```bash
pip install -r requirements-dev.txt
cd src
pytest -q
```

The tests need no MongoDB, Qdrant or Cohere. They check that the app starts, that every prompt has a text, and that invalid messages are rejected.

`.github/workflows/ci.yml`:

1. **test:** installs the dependencies, runs `ruff` (syntax errors and undefined names) and the tests.
2. **docker:** on pull requests, builds the image to check the `Dockerfile`; on a push to `main`, builds it and publishes `ghcr.io/nouranwar/mini-rag:latest` (and a tag with the commit hash).

## Project structure

```
.
├── .github/workflows/ci.yml    # test, build and publish the image
├── docker/docker-compose.yml   # MongoDB + the app
├── Dockerfile
├── requirements*.txt           # app, dev and evaluation dependencies
└── src/
    ├── main.py                 # app startup (clients for Cohere, Qdrant, MongoDB)
    ├── routes/                 # data, embed, search, generation, chat endpoints
    ├── controllers/            # business logic (processing, embedding, search, generation)
    ├── models/                 # MongoDB models, schemas and enums
    ├── stores/                 # Cohere (LLM) and Qdrant (vector DB) providers, prompt texts
    ├── helpers/                # settings and logging
    ├── evaluation/             # evaluation runner, metrics and the golden dataset
    └── tests/
```

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| The app in Docker cannot reach MongoDB | Inside a container `localhost` is the container itself. Use the compose file (it sets `mongodb://mongodb:27017`) or `host.docker.internal`. |
| `docker pull` says *denied* | The package is private. Log in to `ghcr.io` with a token that has `read:packages`, or make the package public in GitHub. |
| *Storage folder … is already accessed by another instance of Qdrant* | Only one process can use the local Qdrant folder. Stop the API before running the evaluation, or the other way round. |
| Search finds nothing for a new file | Run `/data/process` and then `/embed/index` again after every upload. |
| Cohere error 429 | The trial key hit its rate limit. Wait a minute, then repeat the request: indexing continues from where it stopped. |
