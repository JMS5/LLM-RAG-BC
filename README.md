# LLM-RAG-BC

Retrieval-augmented generation (RAG) over your own PDF files. Put any PDFs in `base/` and ask questions about them. The project started with Banco Central do Brasil reports, and the committed database still holds those, but the pipeline works on any PDF.

The repo has two parts:

- **The Streamlit app** (`app_doclin.py`): a chat that searches a Chroma database built from the PDFs and answers from the passages it finds, with sources and pages. Answers are extractive: no LLM is called.
- **The RAG lab** (`notebooks/rag_lab.py`): an interactive [marimo](https://marimo.io) notebook for trying each stage of a RAG pipeline on any of the PDFs and comparing the options for quality and speed.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
uv sync                    # the app only
uv sync --group build      # + Docling, to rebuild the database
uv sync --group notebook   # + everything the RAG lab needs
```

On Windows with Smart App Control on, psygnal (used by wigglystuff's widgets) is built from source as pure Python: its compiled DLLs get blocked. `pyproject.toml` sets this (`no-binary-package`), so `uv sync` handles it.

`requirements.txt` is kept for Streamlit Cloud.

## The Streamlit app

```bash
uv run streamlit run app_doclin.py
```

The app reads the database in `db_docling/`. The committed copy was built from the Banco Central reports. To use your own documents, put your PDFs in `base/` (ignored by git) and rebuild it:

```bash
uv run --group build python criar_db_doclin.py
```

The script stops if `db_docling/` already exists, so rename or delete the old one first.

Two parts of `app_doclin.py` were tuned for the original reports. When a question mentions rates ("taxa", "juros") or dates and meetings ("data", "reunião"), `ampliar_pergunta_para_busca` adds Selic and Copom terms to the search, and `gerar_resposta_extrativa` ranks sentences with the Selic, percentages or meeting dates higher. With other documents these tweaks can pull answers off course, so adapt or remove them. The page title, "Agente Virtual Financeiro", is also from the original project.

`criar_db_doclin.py` parses the PDFs with Docling, splits them with Docling's `HybridChunker`, and embeds the chunks with `paraphrase-multilingual-MiniLM-L12-v2` into the `documentos_pdf` collection.

## The RAG lab

```bash
uv run --group notebook marimo edit notebooks/rag_lab.py   # notebook with code
uv run --group notebook marimo run notebooks/rag_lab.py    # app view, outputs only
```

The notebook goes through the pipeline one stage at a time. Each stage has a menu of options, and its results show how long it took:

1. **Document**: pick a PDF from `base/` (or drop new ones in) and view it.
2. **Embedding model**: any sentence-transformers model.
3. **Chunking**: fixed size, recursive, or Docling, with the parsed text from pypdf or Docling.
4. **Embed & index**: NumPy, FAISS, Chroma or BM25.
5. **Retrieve**: search the index with a question and see the chunks and scores.
6. **Explore the embeddings**: see where the question lands among the chunks. A 2-D map (PCA or UMAP) with the question and its top-k, a similarity curve that shows how clear-cut the retrieval is, and two brushable parallel-coordinates charts ([wigglystuff](https://github.com/koaning/wigglystuff)'s HiPlot widget): one shows where embedding search and BM25 disagree, the other the same projection with 3–12 components and the question as its own line.
7. **Generate**: answer from the retrieved chunks with a local LLM. There are three backends:
   - **transformers**, in the notebook's own process (small models such as Qwen2.5 0.5B on CPU)
   - **Ollama**, at `localhost:11434`
   - **OpenAI-compatible**: any server that speaks the OpenAI chat API, such as LM Studio (`localhost:1234/v1`), llama-server, vLLM, or Ollama's `/v1`

   It reports time to first token, tokens per second and token counts, and shows a thinking model's reasoning apart from its answer.
8. **Experiment log**: every run is saved to `notebooks/runs.jsonl` (ignored by git) to compare settings.

The building blocks are in `notebooks/raglab.py`. To try another vector store or LLM backend, add a class next to the existing ones and register it in the dict at the end of its section: the notebook builds its menus from those dicts.

### Running it in WSL

On Windows, the notebook also runs in WSL. `notebooks/run_lab_wsl.sh` keeps a separate Linux environment in `~/.venvs/llm-rag-bc`, and starts Ollama if it's installed in WSL:

```powershell
wsl -d Ubuntu-24.04 -- bash notebooks/run_lab_wsl.sh edit   # or: run
```

Then open the URL it prints in your Windows browser.
