# Research Assistant

Ask a research question, and a graph of small agents plans the work, searches your documents and the web, writes an answer with numbered citations, then reviews its own draft and goes back for more if something is missing.

It is a FastAPI backend built on LangGraph, with a one-page frontend. 156 tests run without any API key.

## How a question travels

```text
quota check -> decomposer -> router --> your documents (Pinecone) --+
                               ^    \-> the web (Tavily) -----------+-> grader
                               |                                          |
                               |                                          v
                               +------ something is missing ------- reflection <- synthesizer
                                                                          |
                                                                          v
                                                                      formatter -> answer
```

1. **Quota check** stops a user who is over their limit before anything costs money.
2. **Decomposer** splits the question into sub-questions. A request without a real topic is turned away here.
3. **Router** picks documents, the web, or both. All sub-questions are searched at the same time.
4. **Grader** throws out results that do not help.
5. **Synthesizer** writes the answer. Any `[n]` that does not point at a real source is removed.
6. **Reflection** checks the draft for gaps and can send it back, up to a fixed number of rounds.

## Decisions worth a look

- **A small model does the sorting, a large one does the writing.** `gpt-4o-mini` splits, grades and reviews. `gpt-4o` only writes the final text, where quality shows.
- **State is saved after every step.** LangGraph's checkpointer stores each run, so one that dies half way can continue from its last finished step.
- **Answers stream.** Progress goes to the browser as server-sent events while the graph is working.
- **Adding a document twice does not duplicate it.** The id of every chunk is a hash of its source and position.
- **The vector store can be swapped.** Search and ingestion only use a small `VectorStore` interface, so leaving Pinecone means writing one new class.
- **Tokens are really checked.** Requests need a Supabase JWT, and its signature, audience and expiry are verified.

## Run it

You need keys for OpenAI, Pinecone and Tavily, and a Supabase project for sign-in. The tests run on Python 3.12.

```bash
pip install -r requirements.txt

export OPENAI_API_KEY=...
export PINECONE_API_KEY=...
export PINECONE_INDEX_HOST=...
export TAVILY_API_KEY=...
export SUPABASE_URL=...          # or SUPABASE_JWT_SECRET for older projects
uvicorn app.main:app
```

`DATABASE_URL` is optional. Without it, runs, jobs and quotas are kept in memory. To keep them in Postgres, run `supabase_schema.sql` first.

| Endpoint | What it does |
| --- | --- |
| `POST /research/query` | Start a run, returns its id |
| `GET /research/{id}/stream` | Follow it live |
| `GET /research/{id}/result` | Get the finished answer |
| `POST /ingest/document` | Add a PDF, a web page or plain text |
| `GET /ingest/{job}/status` | See how an upload is going |

`index.html` is the frontend. Open it in a browser and point it at the server.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The outside services are replaced by fakes at the edge, so the graph, retries, streaming, sign-in, quotas and ingestion all run for real.

## Known gaps

- A second round searches with the same sub-questions as the first, so it rarely finds anything new. It should search for what the review said was missing.
- The web page loader does not block private network addresses. Do not open uploads to people you do not trust.
- Continuing a stopped run works in code (`resume_graph_and_publish`) but has no endpoint yet.

## Where things are

```text
app/graph/       the agents and how they are connected
app/llm/         OpenAI calls, retries, prompts
app/retrieval/   Pinecone and Tavily
app/ingestion/   loading, chunking and storing documents
app/api/         routes, streaming, sign-in
tests/           one folder per part
```
