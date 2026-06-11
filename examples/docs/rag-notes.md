# RAG Notes

This starter project shows a practical Retrieval-Augmented Generation workflow.
It reads local documents, splits them into chunks, embeds those chunks, stores
them in a SQLite index, and retrieves the most relevant chunks for a question.

The default embedder is local and deterministic, so the retrieval layer works
without API keys or network calls. If `OPENAI_API_KEY` is available, the `ask`
command can send the retrieved context to an OpenAI model and produce a cited
answer.

To add your own knowledge base, place Markdown, text, code, JSON, YAML, or CSV
files into a folder and run `python -m rag ingest <folder>`.

Good RAG answers depend on useful source material, readable chunk sizes, and a
prompt that tells the model to stay grounded in retrieved context.
