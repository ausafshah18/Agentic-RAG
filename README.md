# Agentic RAG with LangGraph

A stateful, decision-driven **Retrieval-Augmented Generation (RAG)** pipeline built with **LangGraph**, **LangChain**, **FAISS**, **HuggingFace Embeddings**, and **Groq**.

Unlike traditional RAG pipelines that unconditionally query a vector store for every prompt, this agentic workflow evaluates each incoming question first and dynamically routes between **context-grounded retrieval** and **direct LLM generation**.

---

## Architecture & Workflow

The pipeline is modeled as a stateful directed graph (`StateGraph`) in LangGraph with conditional routing:

```mermaid
flowchart TD
    START([Start]) --> decide["decide (decide_retrieval)"]
    decide -->|"needs_retrieval == True"| retrieve["retrieve (retrieve_documents)"]
    decide -->|"needs_retrieval == False"| generate["generate (generate_answer)"]
    retrieve --> generate
    generate --> END([End])
```

### Graph State (`AgentState`)
Every node reads from and updates a shared typed state:

```python
class AgentState(TypedDict):
    question: str
    documents: List[Document]
    answer: str
    needs_retrieval: bool
```

### Node Responsibilities
1. **`decide` (`decide_retrieval`)**: Analyzes the user's `question` to determine whether external knowledge-base retrieval is required (`needs_retrieval`).
2. **`retrieve` (`retrieve_documents`)**: Queries the **FAISS** vector store using semantic similarity (`all-MiniLM-L6-v2` embeddings) and populates `documents` in the state.
3. **`generate` (`generate_answer`)**: Generates the final `answer` using `ChatGroq` (`openai/gpt-oss-20b`, `temperature=0`). When retrieved `documents` are present, it grounds the response in the retrieved context; otherwise, it falls back to a direct LLM response.

---

## Key Highlights

- **Conditional Agentic Routing**: Uses `StateGraph.add_conditional_edges` (`should_retrieve`) to avoid unnecessary vector-store lookups when retrieval is not needed.
- **Fast Local Semantic Search**: Encodes documents with `sentence-transformers/all-MiniLM-L6-v2` via `HuggingFaceEmbeddings` and indexes them in an in-memory **FAISS** vector store.
- **Low-Latency LLM Inference**: Integrates **Groq** (`ChatGroq`) for fast, deterministic (`temperature=0`) answer synthesis.
- **Reproducible Python 3.13 Environment**: Configured with `pyproject.toml`, `uv.lock`, `.python-version`, and `requirements.txt`.

---

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **Agent Orchestration** | `langgraph`, `langchain`, `langchain-core`, `langchain-community` |
| **LLM Provider** | `langchain-groq` (`openai/gpt-oss-20b`) |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| **Vector Store** | `faiss-cpu` |
| **Environment & Tooling** | Python `3.13.2`, `uv`, `python-dotenv`, `ipykernel` |

---

## Project Structure

```text
Agentic RAG/
├── notebook/
│   └── agenticrag.ipynb   # Core LangGraph Agentic RAG implementation & test runs
├── main.py                # Project entry point
├── pyproject.toml         # Project metadata & dependencies (PEP 621 / uv)
├── requirements.txt       # Pip-compatible dependency list
├── uv.lock                # Locked dependency tree for reproducible installs
├── .python-version        # Pinned Python version (3.13.2)
└── README.md              # Project documentation
```

---

## Getting Started

### Prerequisites
- Python **3.13+**
- A **Groq API Key** (set as `GROQ_API_KEY`)

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd "Agentic RAG"
```

### 2. Install Dependencies

**Using `uv` (Recommended):**
```bash
uv sync
```

**Using `pip`:**
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the project root:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run the Notebook
Open `notebook/agenticrag.ipynb` in Jupyter or VS Code, select the `.venv` Python kernel, and execute the cells sequentially.

---

## Example Usage

The notebook provides an `ask_question(question: str)` helper that initializes `AgentState` and invokes the compiled LangGraph app:

```python
result = ask_question("What is LangGraph?")
```

**Sample Verified Output (`"How does RAG work?"`):**
- **Routing Decision (`needs_retrieval`)**: `True`
- **Retrieved Documents**: `4`
- **Answer**: Synthesizes a structured explanation of RAG's **Retrieval** (vector encoding, similarity search, top-$k$ context assembly) and **Generation** (context-conditioned LLM synthesis to reduce hallucinations) stages.

---

## Roadmap & Future Improvements

- [ ] **LLM-Based Routing**: Upgrade `decide_retrieval` from a keyword heuristic to an LLM/tool-calling classifier.
- [ ] **Self-Correction Loop (Corrective RAG)**: Add a relevance-grading node and query-rewriting cycle when retrieved chunks are insufficient.
- [ ] **Document Ingestion Pipeline**: Connect `pypdf` / `pymupdf` and `RecursiveCharacterTextSplitter` to index custom PDF knowledge bases with persistent FAISS or ChromaDB storage.
