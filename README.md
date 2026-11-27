# Multimodal RAG Document Assistant

Ask questions about a PDF and get answers drawn from its text, tables **and** images. Each answer shows the text, tables and images it was based on.

## How it works

1. **Extract:** `unstructured` (hi-res mode) splits the PDF into text chunks, tables (kept as HTML) and images.
2. **Summarize:** Llama 3 70B on Groq summarizes every element. Images are downscaled first to save tokens, and calls are batched with exponential backoff to stay inside rate limits.
3. **Index:** the summaries are embedded with `BAAI/bge-small-en-v1.5` and stored in Chroma. A LangChain `MultiVectorRetriever` links each summary back to its original text, table or image.
4. **Answer:** the RAG chain retrieves the most relevant elements and answers with page references.

The notebook `langchain_multimodal.ipynb` walks through the same pipeline step by step, using GPT-4o-mini for the image summaries.

## Stack

Python · LangChain · Groq (Llama 3 70B) · Chroma · Hugging Face embeddings · unstructured · Streamlit

## Run it

```bash
pip install -r requirements.txt
pip install -e .
```

Create a `.env` file:

```
GROQ_API_KEY=your_groq_key
HF_TOKEN=your_huggingface_token
```

Then start the app:

```bash
streamlit run src/multimodal_rag/app.py
```

`unstructured`'s hi-res mode also needs Poppler and Tesseract installed on your system.

## Project structure

```
src/multimodal_rag/
├── app.py          # Streamlit UI: upload a PDF, then ask questions
├── extractors/     # PDF partitioning into text, tables and images
├── models/         # element summarizer and RAG chain
├── vectorstore/    # Chroma + multi-vector retriever
├── config/         # settings and API keys
└── utils/          # rate limiting, image processing
```
