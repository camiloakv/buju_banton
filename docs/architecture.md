# Architecture Reference

> For the macro architecture (C4 component diagram), see the [System Container Diagram](../README.md#architecture).


# UML Class Diagram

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
classDiagram
    class RAGPipeline {
        +Retriever retriever
        +PromptBuilder prompt_builder
        +Generator generator
        +run(query: str) RAGResponse
        +stream(query: str) RAGResponse
    }

    class Retriever {
        +Embedder embedder
        +VectorStore store
        +int top_k
        +retrieve(query: str) List~Tuple~Document, float~~
    }

    class PromptBuilder {
        +int max_context_chars
        +build(query: str, results: List~Tuple~Document, float~~) Tuple~str, str~
    }

    class Generator {
        <<query/generator.py>>
        +str model
        +int max_tokens
        +str base_url
        -_check_connection() None
        +generate(system_prompt: str, user_message: str) str
        +stream(system_prompt: str, user_message: str) Iterator~str~
    }

    class RAGResponse {
        <<dataclass>>
        +str query
        +str answer
        +List~Tuple~Document, float~~ sources
    }

    class QueryRequest {
        <<Pydantic>>
        +str question
        +int top_k
    }

    class SourceDocument {
        <<Pydantic>>
        +str source
        +int chunk_index
        +float score
        +str preview
    }

    class QueryResponse {
        <<Pydantic>>
        +str question
        +str answer
        +List~SourceDocument~ sources
    }

    class HealthResponse {
        <<Pydantic>>
        +str status
        +bool ollama
        +bool vector_store
        +int total_chunks
    }

    RAGPipeline *-- Retriever : owns
    RAGPipeline *-- PromptBuilder : owns
    RAGPipeline *-- Generator : owns
    RAGPipeline ..> RAGResponse : returns
    QueryResponse *-- SourceDocument : contains
```


# UML sequence diagram (runtime flows)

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
sequenceDiagram
    autonumber
    actor Client
    participant App as FastAPI (api/app.py)
    participant Deps as dependencies.py (@lru_cache)
    participant Router as query_router (/query)
    participant Pipe as RAGPipeline
    participant Ret as Retriever (FAISS)
    participant PB as PromptBuilder
    participant Gen as Generator (Ollama)

    Note over App,Deps: Application Startup
    App->>+Deps: get_pipeline()
    Deps-->>-App: Cached RAGPipeline singleton

    alt Batch Mode: POST /query
        Client->>+Router: POST /query (QueryRequest)
        Router->>+Pipe: run(request.question)
        Pipe->>+Ret: retrieve(query)
        Ret-->>-Pipe: [(Document, score), ...]
        Pipe->>+PB: build(query, results)
        PB-->>-Pipe: (system_prompt, user_message)
        Pipe->>+Gen: generate(system_prompt, user_message)
        Gen-->>-Pipe: answer: str
        Pipe-->>-Router: RAGResponse
        Router-->>-Client: 200 OK (QueryResponse)
    else Streaming Mode: GET /query/stream (SSE)
        Client->>+Router: GET /query/stream?question=...
        Router->>+Ret: pipeline.retriever.retrieve(question)
        Ret-->>-Router: results
        Router->>+PB: pipeline.prompt_builder.build(question, results)
        PB-->>-Router: (system_prompt, user_message)
        Router->>+Gen: pipeline.generator.stream(system_prompt, user_message)
        loop For each chunk
            Gen-->>Router: token: str
            Router-->>Client: SSE event="token"
        end
        deactivate Gen
        Router-->>-Client: SSE event="done" (sources JSON)
    end
```

