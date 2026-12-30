# RAG pipeline from scratch

<!--
<p align="right"><i>
Raggamuffin music (or simply ragga) is a subgenre of dancehall and reggae music. The instrumentals primarily consist of electronic music with heavy use of sampling.<br>
<br>
en.wikipedia.org/wiki/Ragga
</i></p>
-->

<p>
<img src="https://img.shields.io/badge/LangChain-ffffff?style=flat&logo=langchain&logoColor=1b3b3a" />
<img src="https://img.shields.io/badge/ollama-000000?style=flat&logo=ollama&logoColor=white" />
<img src="https://img.shields.io/badge/MLflow-404D59?style=flat&logo=mlflow" />
<img src="https://img.shields.io/badge/FastAPI-404D59?style=flat&logo=fastapi" />
</p>

A FastAPI service that ingests documents, chunks and embeds them, answers questions with citations, and logs eval metrics to MLflow.


## Architecture

The following is the marco architecture. For class and sequence diagrams, see the [System Architecture Documentation](docs/architecture.md).


<!--C4 Component Diagram (Macro Architecture)-->
```mermaid
---
config:
  theme: base
  themeVariables:
    primaryColor: "#eef2ff"
    primaryTextColor: "#1e293b"
    primaryBorderColor: "#6366f1"
    lineColor: "#64748b"
    secondaryColor: "#f8fafc"
    tertiaryColor: "#f1f5f9"
    fontFamily: "ui-sans-serif, system-ui, sans-serif"
    fontSize: "14px"
  flowchart:
    curve: basis
    nodeSpacing: 45
    rankSpacing: 55
---
flowchart TB
    User([API Client])
    Docs[(PDF Documents<br/>data/)]

    subgraph App["RAG Service"]
        API["Web API Layer<br/>(api/app.py, routers/)"]
        Ingest["Ingestion Pipeline<br/>(ingest.py, ingestion/)"]
        Query["Query Engine<br/>(query/pipeline.py)"]
        Eval["Evaluation Suite<br/>(evaluate.py, eval/)"]
    end

    FAISS[("FAISS Vector Store<br/>(vector_store/)")]
    MLflow[("MLflow Tracking<br/>(mlflow.db)")]
    Ollama["Local Ollama Server<br/>(http://localhost:11434)"]

    Docs --> Ingest
    Ingest --> FAISS
    User -->|POST /query & GET /query/stream| API
    API --> Query
    Query --> FAISS
    Query --> Ollama
    Eval --> Query
    Eval --> MLflow
```

## Installation

Clone the repository, run `uv sync`, and add your PDF documents to the `data/` folder.

By default this repo uses `llama3.1`. If you want to use a local model follow the steps to download it first:

- Install Ollama:
  - macOS / Linux: `curl -fsSL https://ollama.com/install.sh | sh`
  - Windows: `irm https://ollama.com/install.ps1 | iex`

- Download a model, examples:
  ```bash
  ollama pull llama3.1
  ollama pull llama3.2
  ollama pull mistral
  ollama pull mistral-nemo
  ollama pull gemma2
  ollama pull phi3
  ollama pull qwen2.5
  ```

- Check downloaded models with `ollama list`


## Usage

A frontend is under development. You can test the service via an API query. There are three stages:

- Ingestion and query with manual run:
  - Data Ingestion: `python ingest.py`
  - Query (optional, hardcoded question): `python run.py`
- Evaluation through RAGAs and MLflow:
  - Run evaluation: `python evaluate.py`
  - Follow results in MLflow: `mlflow ui`
- Serving with FastAPI:
  - Start the API: `uvicorn api.app:app --reload --port 8000`
  - Test batch endpoint:
    ```
    curl -X POST http://localhost:8000/query \
         -H "Content-Type: application/json" \
         -d '{"question": "What is encoder-decoder attention?", "top_k": 5}'
    ```
  - Test streaming endpoint:
    ```
    curl -N "http://localhost:8000/query/stream?question=What+is+encoder-decoder+attention"
    ```


## Evaluation

- Faithfulness
- Answer relevancy
- Context precision
- Context recall


## Project structure

```
├───api/
│   ├───routers/
│   │   ├───health.py
│   │   └───query.py
│   ├───app.py
│   ├───dependencies.py
│   └───schemas.py
├───data/
├───eval/
│   ├───dataset.py
│   ├───evaluator.py
│   ├───evaluator_concurrent.py
│   └───tracker.py
├───ingestion/
│   ├───chunker.py
│   ├───embedder.py
│   └───vector_store.py
├───query/
│   ├───generator.py
│   ├───generator_anthropic.py
│   ├───generator_factory.py
│   ├───generator_ollama.py
│   ├───pipeline.py
│   ├───prompt_builder.py
│   └───retriever.py
├───vector_store/
├───config.py
├───evaluate.py
├───ingest.py
├───mlflow.db
├───run.py
├───test_chunker.py
└───test_retrieval.py
```


## Roadmap

- Support for other document formats.
- Containerization with Docker.
- UI: document loading and chatbot.

<!--
- Containerizing with Docker
- Async retrieval pipelines with Airflow
- Monitoring retrieval quality over time → MLflow
- Advanced: re-ranking, caching, streaming responses
-->

## Tech stack

- Langchain community: `Ollama`, `HuggingFaceEmbeddings`.
- FAISS.
- MLflow + RAGAs.
- FastAPI.

<!--
- Anthropic SDK (optional).
- uvicorn sse-starlette
- pdfplumber
-->
