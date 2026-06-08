# Multi-Agent RAG Research Assistant

An AI-powered corporate research assistant that processes PDFs, text documents, and images. It features hybrid retrieval (Dense + Sparse matching combined via Reciprocal Rank Fusion and Cross-Encoder reranking), a LangGraph routing network, input/output guardrails, visual Q&A fallback (using SmolVLM2), evaluation metrics, and a premium web interface with live-streaming agent activity logs.

---

## Technical Stack & Architecture

- **Core Orchestrator**: LangGraph, Python FastAPI, Uvicorn
- **LLM Synthesis**: Groq API (Llama-3.3-70B-versatile)
- **Vector Database**: ChromaDB
- **Embedding Models**: Sentence-Transformers (`all-MiniLM-L6-v2` for text, `clip-ViT-B-32` for image/text cross-modal matching)
- **Keyword Search**: Rank-BM25
- **Reranker**: Cross-Encoder (`ms-marco-MiniLM-L-6-v2`)
- **Web Search API**: Tavily Search API
- **VLM (Visual Q&A)**: SmolVLM2 (via HuggingFace Inference API or local simulated fallback)
- **Frontend**: HTML5, Vanilla CSS (Premium Glassmorphism dark mode), Vanilla JS (Server-Sent Events streaming)

---

## How Each Component Was Built

### 1. Document Ingestion Pipeline (`ingest.py`)
- **Folder Scan**: Recursively searches the `documents/` directory for `.txt`, `.pdf`, and `.md` files.
- **Parsing**: Extracts text blocks from standard text files and reads pages sequentially from PDFs using `pypdf`.
- **Text Chunking**: Implements a recursive splitting logic that divides large text documents into overlapping segments of approximately 500 characters, ensuring semantic boundaries are preserved.
- **Dense Vector Indexing**: Generates dense numerical embeddings for each text chunk using the `all-MiniLM-L6-v2` sentence-transformer and uploads them into a ChromaDB collection named `doc_text_chunks` using Cosine Similarity metric.
- **Sparse Keyword Indexing**: Tokenizes all text chunks and builds a BM25 index using the `rank_bm25` package. The index is serialized directly to disk (`bm25_index.pkl`) along with the chunk metadata map (`chunks.pkl`).
- **Visual Asset Indexing**: Scans for image files (`.png`, `.jpg`, `.jpeg`). It computes visual embeddings using a multi-modal CLIP model (`clip-ViT-B-32`) and indexes them in a separate ChromaDB collection (`doc_image_chunks`). This allows searching for relevant charts or diagrams using natural language query matching.

### 2. Hybrid Retrieval & Reranking (`retrieve.py`)
- **Dual Engine Lookup**:
  1. **Dense Search**: Converts the text query into a vector and retrieves the top-15 matches from ChromaDB based on cosine similarity scores.
  2. **Sparse Search**: Tokenizes the text query and performs a keyword match across the serialized BM25 index to fetch the top-15 matches.
- **Reciprocal Rank Fusion (RRF)**: Merges the dense and sparse candidate lists. It computes a combined score for each document chunk based on its rank in both systems:
  $$RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$
  (where $k = 60$). This bubbles up documents that perform well in both keyword-matching and semantic similarity.
- **Neural Reranking**: Submits the top-15 RRF candidates to a `CrossEncoder` model (`ms-marco-MiniLM-L-6-v2`). The reranker evaluates the exact question-document pair and returns the top $K$ (default 5) highest-scoring contexts.
- **Image Retrieval**: Computes the text embedding of the query and searches the CLIP image index to retrieve the most relevant visual assets (charts, graphics) mapping to the question.

### 3. LangGraph Orchestrator & Guardrails (`app/agent.py`)
State transitions are controlled by a custom `StateGraph` compiled with the following nodes:
- **Input Guardrails Node**: Validates the query for safety. It applies local regular expressions to identify PII leaks (emails, phone numbers) and uses a Groq LLM prompt check to intercept jailbreaks or prompt injections. Flagged queries skip execution and route to the blocker page.
- **Router Node**: Prompts Groq (Llama 3.3) to classify if the query needs internal knowledge (`"docs"`), general web lookup (`"web"`), or both (`"both"`).
- **Document Retrieval Agent**: Executes the hybrid retrieval pipeline to fetch text chunks and CLIP-matched images.
- **Web Search Agent**: Executes real-time web searches using Tavily Search API.
- **Visual Q&A (SmolVLM2) Node**: Triggered when images/charts are retrieved. If an `HF_TOKEN` is present, it makes an API request to the `SmolVLM-Instruct` model on HuggingFace. If offline or token-less, it invokes a local simulated LLM analyzer using OCR descriptions.
- **Synthesis Node**: Combines retrieved documents, web results, and chart analysis into a markdown response with inline citations (e.g. `[1]`, `[Web 1]`, `[SmolVLM2]`).
- **Output Guardrails Node**: Checks the synthesized answer for hallucinations. If a contradiction is detected, it requests a synthesis retry (up to 2 times). After that, it appends a security warning banner.
- **RAGAS-like Evaluator Node**: Asks Groq to grade the final response on three metrics: **Faithfulness** (relevance to context), **Answer Relevance** (relevance to query), and **Context Precision** (source accuracy).

### 4. FastAPI Server & Log Interceptor (`app/main.py`)
- **SSE Stream (`/api/logs`)**: Creates an asynchronous stream client queue.
- **Log Interceptor**: Rewrites the agent logging function dynamically. Whenever an agent node outputs a log, it distributes the message to all active Server-Sent Events (SSE) subscribers.
- **Executor Offloading**: Runs the synchronous LangGraph query and embedding calculations within a background threadpool executor (`run_in_executor`) to prevent blocking the async FastAPI event loop.
- **Static Assets Mount**: Serves the frontend folder containing static UI assets.

### 5. Premium Web UI (`app/static/`)
- **Styling (`styles.css`)**: Implements a dark mode layout using variable tokens, glassmorphism borders (`backdrop-filter`), hover micro-animations, and styled custom scrollbars built using the modern `scrollbar-color` CSS standard.
- **Live Terminal (`app.js`)**: Connects to the SSE endpoint to stream live logs into a retro-styled console window. Color-codes logs based on source (e.g. blue for Router, violet for Retrieval, red for Guardrails).
- **Evaluation Dashboard**: Renders circular gauges dynamically. The script updates the custom CSS property `--percent` on the progress circles, animating them to the scored percentage values (0-100%).

---

## How to Set Up and Run

### 1. Configure the Environment
Create a `.env` file in the root directory:
```env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
HF_TOKEN=your_hugging_face_token_here (optional, for SmolVLM2 API)
```

### 2. Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Place Documents for Ingestion
Add any documents (PDFs, text files) or charts (PNGs, JPGs) you want to query inside the `documents/` folder.

### 4. Run Ingestion (CLI test)
```bash
python ingest.py
```
This scans your files, extracts text, generates embeddings, builds the vector database (`chroma_db/`), and serializes the BM25 index.

### 5. Test Retrieval (CLI test)
```bash
python retrieve.py "your research question here"
```
This performs a hybrid search (dense + sparse), runs Reciprocal Rank Fusion, applies cross-encoder reranking, and prints the top matching chunks.

### 6. Start the Web Application
```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your web browser.

---

## How to Improve Further (Future Ideas)

Here are the key avenues to enhance this architecture for production readiness:

1. **Incremental Ingestion**:
   - *Current limitation*: Re-ingesting the folder cleans the entire database and re-embeds everything.
   - *Improvement*: Compute MD5 file hashes during ingestion. Store hashes on disk, scan the folder, and only process new, deleted, or modified documents.

2. **Dedicated Visual Model Hosting**:
   - *Current limitation*: SmolVLM2 runs via the HuggingFace Inference API, which can suffer from cold starts or rate limits.
   - *Improvement*: Run `SmolVLM2` locally on a dedicated CUDA/MPS backend (e.g., using `vLLM` or `Ollama`) to achieve private, fast multi-modal Q&A.

3. **Multi-Turn Conversational Memory**:
   - *Current limitation*: Each query is independent (stateless RAG).
   - *Improvement*: Store conversation history in the LangGraph state. Use a query-rewriting LLM agent node to reformulate the user's latest follow-up question based on the conversation history before passing it to the retriever.

4. **Visual Chunk Alignment**:
   - *Current limitation*: PDFs are parsed for text, and images are embedded separately.
   - *Improvement*: Use a layout parser (like `Unstructured` or `LayoutLM`) to capture the spatial locations of charts and tables relative to the text. Store text chunks with links to the corresponding images on the same page.

5. **Production-Grade Guardrail Integration**:
   - *Current limitation*: Guardrails are evaluated using general LLM prompts.
   - *Improvement*: Implement specialized guardrail frameworks (e.g., **Llama Guard 3** or **NeMo Guardrails**) for faster latency and strict compliance.
