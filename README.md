# Book Code

Working code for every example in the book. This repository is kept up to date when models and libraries change, so if the printed code stops working, the version here is the one to use.

## Model names change. This repo is the source of truth.

AI providers release new models and retire old ones every few months. The model names printed in the book were current when it went to press, and some will be replaced by the time you read it.

If an example fails with a "model not found" or deprecation error, the code is usually fine. Only the model name needs to change. Check the table below for the current names, or pull the latest version of this repo.

### Current models and libraries

| Purpose | Name | Last verified |
|---|---|---|
| Chat (small, fast, low cost) | `gpt-6-luna` | 2026-11-30 |
| Embeddings | `text-embedding-3-small` | 2026-11-30 |
| Vector database | `chromadb` 1.5.x | 2026-11-30 |
| OpenAI client | `openai` 3.x | 2026-11-30 |
| BM25 keyword search | `rank-bm25` 0.2.x | 2026-12-07 |
| Managed vector database | `pinecone` 10.x | 2026-12-07 |

Tested with Python 3.12 and 3.14.

## Setup

You need Python 3.12 or later (Chapter 5's LangChain packages require at least 3.11) and, for the OpenAI examples, an OpenAI API key with billing or credits set up.

### Option 1: venv and pip (what the book uses)

```bash
python -m venv venv
source venv/bin/activate           # macOS / Linux
venv\Scripts\activate              # Windows Command Prompt
venv\Scripts\Activate.ps1          # Windows PowerShell

python -m pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Option 2: uv

```bash
uv sync
```

### Add your API key

Copy the example file and put your key in it:

```bash
cp .env.example .env
```

`.env` should contain one line, with no quotes or `export` needed:

```
OPENAI_API_KEY=sk-your-own-key
```

`.env` is already in `.gitignore`. Never commit it or paste your key into code you share.

## Examples

Run each script from its folder, with the environment active and `.env` in the repo root.

| Folder | Script | What it shows | API key? |
|---|---|---|---|
| `chat-vs-embedding/` | `chat.py` | A chat response from `gpt-6-luna` (Responses API) | Yes |
| | `embedding.py` | The same question as an embedding vector | Yes |
| `chroma/` | `app.py` | In-memory client, upsert three greetings, query them | No |
| | `chroma_emb.py` | Chroma's default embedding function on its own | No |
| | `chroma_persist.py` | Persistent client that saves four records to `./db/chroma_persist` | No |
| | `raw_embed.py` | Load the key from `.env` and request an OpenAI embedding | Yes |
| | `chroma_openai_emb.py` | In-memory Chroma collection that uses OpenAI embeddings | Yes |
| | `chroma_openai_lab.py` | Coding lab: a persistent collection with OpenAI embeddings. Run it once, then comment out the upsert loop, change the query to `"find document related to Turing Test"`, and run it again. | Yes (both runs) |

Collections that use OpenAI embeddings measure cosine distance. Collections that use Chroma's default embedding function measure squared Euclidean distance. That's why the two kinds of example print different-sized distances.

The first time you run a Chroma example, Chroma downloads its default embedding model (about 80 MB). Later runs start immediately.

## Chapter 4: RAG pipeline

`vector_db_llm.py` (in the repo root) loads the articles in `data/news_articles/`, splits them into 1,000-character chunks with a 20-character overlap, embeds each chunk with `text-embedding-3-small`, stores 184 chunks in `./db/chroma_persistent_storage`, and answers a question with `gpt-6-luna` using the Responses API.

```bash
python vector_db_llm.py
```

The first run indexes the articles (about a minute). On later runs, comment out the loading and splitting code and the embedding and upsert loops, as the book describes. Keep `client = OpenAI()` active.

## Chapter 5: LangChain

| Script | What it does |
|---|---|
| `lang_test.py` | Sends a system and a user message to `gpt-6-luna` through LangChain's `ChatOpenAI` |
| `vector_db_llm_lang_chain.py` | Loads the articles as LangChain documents, splits them (1,000/200), stores 233 chunks in `./db/chroma_db_real_world`, inspects a retrieval, and answers "Talk about Databricks news" with an LCEL chain |

```bash
python lang_test.py
python vector_db_llm_lang_chain.py
```

Chapter 5 doesn't use `langchain-community`, which LangChain sunset in May 2026. The articles are loaded with a short function built on `langchain-core` instead. The vector store receives stable IDs (`chunk_0`, `chunk_1`, …), so re-running the script updates the same records instead of adding duplicates.

## Chapter 6: Chunking

| Script | What it does |
|---|---|
| `chunking/prod_ready.py` | `smart_chunker()`: tries `semantic_split()` first and falls back to the recursive splitter when a chunk exceeds 2,000 characters or semantic splitting fails (for example, with no API key) |
| `hybrid_search/hybrid_search.py` | Searches six technical documents with Chroma (vector) and BM25 (`rank_bm25`), then fuses the two rankings with weighted reciprocal rank fusion, for five queries |
| `chunking/semantic_chunking.py` | Splits a short API guide with a recursive splitter (400/50) and with `semantic_split()` (90th percentile), prints both sets of chunks, stores each set in its own in-memory Chroma collection, and runs four questions against both |

```bash
python chunking/semantic_chunking.py
python chunking/prod_ready.py
python hybrid_search/hybrid_search.py
```

Chapter 6 doesn't use `SemanticChunker` from `langchain-experimental`, which LangChain sunset along with `langchain-community`. `semantic_split()` does the same job in about 30 lines: it embeds each sentence with its neighbors and starts a new chunk where the cosine distance between neighbors is above a percentile. The recursive splitter sets `keep_separator="end"` so that each period stays at the end of its sentence.

The hybrid search uses `rank_bm25` directly instead of `BM25Retriever` (`langchain-community`) and `EnsembleRetriever` (`langchain-classic`). BM25 leaves out documents that score 0, and the fusion counts ranks from 1, as `EnsembleRetriever` does.

Embeddings vary slightly between API calls, so your semantic boundaries can differ a little from the book's.

## Chapter 7: Pinecone

| Script | What it does |
|---|---|
| `pinecone_intro.py` | Creates the `quickstart` index (8 dimensions, Euclidean, AWS us-east-1) if it doesn't exist, upserts three vectors with `genre` metadata into `namespace1`, and queries it with an `action` filter |
| `pinecone_db_llm_lang_chain.py` | Splits the 21 articles into 229 passages, writes them to the `news-articles` index with stable IDs (`chunk_0`, …) and the text in metadata, searches them, and answers questions with an LCEL chain and `gpt-6-luna` |
| `pinecone_cleanup.py` | Deletes the chapter's two indexes, `quickstart` and `news-articles`, if they exist, and lists what remains. Safe to run more than once |

```bash
python pinecone_intro.py
python pinecone_db_llm_lang_chain.py
python pinecone_cleanup.py
```

Add your Pinecone key to `.env` as `PINECONE_API_KEY=...`, next to `OPENAI_API_KEY`. The Starter plan only allows serverless indexes in AWS us-east-1, and up to five indexes per project. Chapter 7 uses the `pinecone` client (10.x) directly, without `langchain-pinecone`, which requires `pinecone<8`. With the Euclidean metric, scores are squared distances: lower is closer, and an exact match scores 0.

## Chapter 8: PostgreSQL and pgvector

| Script | What it does |
|---|---|
| `pg_vector_section/1-setup/01_docker_setup.sh` | Starts PostgreSQL 18 with pgvector 0.8.7 (`pgvector/pgvector:pg18`) as a container named `pgvector` on port 5432, waits until it accepts connections, and prints its version |
| `pg_vector_section/1-setup/02_basic_connection.py` | Connects from Python with `psycopg2`, enables the `vector` extension, prints its version (`extversion`), and casts `[1,2,3]` to a vector |
| `pg_vector_section/1-setup/04_quick_demo.py` | Creates the `items` table with `vector(3)`, inserts three vectors and orders them by Euclidean distance (`<->`) from `[1,2,3]` |
| `pg_vector_section/2-creating-querying/01_create_table.sql` | Creates the `documents` table (`vector(1536)`, JSONB metadata, `created_at`, unique `content`) and an HNSW cosine index. Run it with `docker exec -i pgvector psql -U postgres < pg_vector_section/2-creating-querying/01_create_table.sql` |
| `pg_vector_section/2-creating-querying/02_insert_vectors.py` | Embeds eight sample documents with `text-embedding-3-small` and inserts them with their metadata. Rerunning it updates the same eight rows instead of adding copies |
| `pg_vector_section/2-creating-querying/03_similarity_search.py` | Embeds "How does vector similarity search work?" and ranks the documents with cosine (`<=>`), Euclidean (`<->`) and inner product (`<#>`), labeling which direction is closer for each |
| `pg_vector_section/2-creating-querying/04_metadata_filtering.py` | Combines cosine search with SQL filters: one category, category + topic + minimum similarity, and documents created in the last N days |

```bash
cd pg_vector_section/1-setup
chmod +x 01_docker_setup.sh
./01_docker_setup.sh
cd ../..
python pg_vector_section/1-setup/02_basic_connection.py
python pg_vector_section/1-setup/04_quick_demo.py
python pg_vector_section/2-creating-querying/02_insert_vectors.py
python pg_vector_section/2-creating-querying/03_similarity_search.py
python pg_vector_section/2-creating-querying/04_metadata_filtering.py
```

The script **stops and removes any existing container named `pgvector`**, and it does not use a volume, so the data lives only as long as the container. If port 5432 is already taken (for example, by a local PostgreSQL), the script stops with Docker's "port is already allocated" error: stop the other server, or change the mapping to another free port such as `5434:5432`. If `psql` isn't installed on your machine, use the copy inside the container: `docker exec -it pgvector psql -U postgres`.

## Chapter 9: pgvector indexes

The index exercises use a separate table of 10,000 synthetic 1,536-dimension vectors, grouped around 2,000 cluster centers. PostgreSQL ignores vector indexes on a table as small as Chapter 8's eight documents, so `documents` stays as it is for the LangChain RAG exercise.

| File | What it does |
|------|--------------|
| `pg_vector_section/4-indexes/sample_data.py` | Generates the sample vectors and 50 query vectors from fixed seeds, so every run uses the same data |
| `pg_vector_section/4-indexes/01_load_sample_vectors.py` | Creates `sample_vectors` and loads the 10,000 vectors with `COPY` (about a second). **Deletes any existing `sample_vectors` table** |
| `pg_vector_section/4-indexes/02_create_hnsw_index.sql` | Builds an HNSW index (`m = 16`, `ef_construction = 64`, the defaults) and checks the plan with `EXPLAIN` |
| `pg_vector_section/4-indexes/03_create_ivfflat_index.sql` | Builds an IVFFlat index with 100 lists, runs `ANALYZE`, shows both index sizes and checks the plan |
| `pg_vector_section/4-indexes/04_index_comparison.py` | Measures exact search, HNSW at several `ef_search` values and IVFFlat at several `probes` values: milliseconds per query and recall@10 against exact search |

```bash
cd pg_vector_section/4-indexes
python 01_load_sample_vectors.py
docker exec -i pgvector psql -U postgres < 02_create_hnsw_index.sql
docker exec -i pgvector psql -U postgres < 03_create_ivfflat_index.sql
python 04_index_comparison.py
```

Both index builds raise `maintenance_work_mem` to 256 MB for the session. With the Docker image's 64 MB default, the IVFFlat build fails and the HNSW build slows down.

The comparison measures one index at a time by dropping the other inside a transaction and rolling it back, so both indexes are still there afterward. Your timings depend on your machine, and HNSW recall changes slightly from build to build.

### LangChain with PGVector

| File | What it does |
|------|--------------|
| `pg_vector_section/5-langchain/vectorstore.py` | `get_vectorstore()`: opens a `PGVector` store with `text-embedding-3-small`. Switches the connection URL to `postgresql+psycopg://`, the psycopg 3 driver `langchain-postgres` uses |
| `pg_vector_section/5-langchain/01_setup_vectorstore.py` | Creates the `documents` collection. LangChain stores it in its own tables, `langchain_pg_collection` and `langchain_pg_embedding`, not in Chapter 8's `documents` table |
| `pg_vector_section/5-langchain/02_add_documents.py` | Adds eight passages with metadata. Uses each passage's topic as its ID, so running it again replaces the eight instead of adding copies |
| `pg_vector_section/5-langchain/03_similarity_search.py` | Basic search, search with scores (PGVector returns the cosine distance, lower is closer), and metadata filters that match this collection's categories and topics |
| `pg_vector_section/5-langchain/04_rag_chain.py` | LCEL RAG chain: PGVector retriever (k=3), a context-only prompt, `gpt-6-luna`. Prints each answer with the passages retrieved for it, so you can check the answer against its evidence |

```bash
cd pg_vector_section/5-langchain
python 01_setup_vectorstore.py
python 02_add_documents.py
python 03_similarity_search.py
python 04_rag_chain.py
```

## Chapter 10: Supabase

| File | What it does |
|------|--------------|
| `pg_vector_section/6-supabase/01_supabase_connection.py` | Connects to your Supabase database, checks that `vector` is enabled, adds a test document to the `production_docs` collection, searches for it, and removes it. Run with `--keep` to leave the document for inspection in the Table Editor |
| `pg_vector_section/6-supabase/03_production_example.py` | `RAGService`: adds three passages to the `production_documents` collection with fixed IDs, searches with a minimum similarity of 0.5 (PGVector's cosine distance converted to similarity), and answers with `gpt-6-luna` from the passages it returns as sources |

Add your project's **Session pooler** connection string to `.env` (Connect in the Supabase dashboard):

```
SUPABASE_DATABASE_URL=postgresql://postgres.[PROJECT-REF]:[YOUR-PASSWORD]@aws-[N]-[REGION].pooler.supabase.com:5432/postgres
```

Copy the string from the dashboard: the pooler host (`aws-0-…` or `aws-1-…`) depends on your project. The direct connection string (`db.[PROJECT-REF].supabase.co`) needs IPv6 unless your project has the IPv4 add-on. The script stops if `SUPABASE_DATABASE_URL` is not set rather than falling back to a local database.

```bash
python pg_vector_section/6-supabase/01_supabase_connection.py
python pg_vector_section/6-supabase/01_supabase_connection.py --keep
python pg_vector_section/6-supabase/03_production_example.py
```

### Chapter 10: Moving from Pinecone to pgvector

| File | What it does |
|---|---|
| `pg_vector_section/7-migration/pinecone_to_pgvector.py` | Exports a Pinecone namespace with `index.list()` and `index.fetch()`, creates a table whose vector dimension and HNSW operator class match the Pinecone index's metric, loads the records with `COPY`, and repeats the Chapter 7 query (with and without the genre filter) on both sides |

Run `pinecone_intro.py` (Chapter 7) first so the `quickstart` index has records, then:

```bash
python pg_vector_section/7-migration/pinecone_to_pgvector.py
```

Pinecone's euclidean score is the squared distance; pgvector's `<->` is the distance itself, so the numbers differ while the ranking matches.

## Chapter 4 data

`data/news_articles/` holds the 21 news articles (UTF-8 `.txt` files) that the Chapter 4 RAG pipeline indexes, including the Databricks/Okera and the TV writers' strike articles used in the examples. Run the Chapter 4 script from the repo root so that `./data/news_articles` resolves.

## Relationship to the Vector Databases course

These examples come from the code for the [Vector Databases course](https://github.com/pdichone/vector-databases-course). They are adjusted to match the book's text:

| Book (`book-code`) | Course repo | Difference |
|---|---|---|
| `chat-vs-embedding/chat.py` | commented example in `raw_emb.py` | The book uses the Responses API (`client.responses.create`). The course uses Chat Completions. Both work. |
| `chroma/app.py` | `app.py` | Same documents and query. The book relies on Chroma's default embedding function implicitly. |
| `chroma/raw_embed.py` | `raw_emb.py` | Renamed to match the book. Same request. |
| `vector_db_llm_lang_chain.py` | `vector_db_llm_lang_chain.py` | The book loads files with its own `load_documents()` instead of `DirectoryLoader`, and uses `langchain_chroma`, `ChatOpenAI` and `./data/news_articles`. Both pass stable IDs to Chroma. |
| `vector_db_llm.py` | `vector_db_llm.py` | The book uses the Responses API, a `split_text()` with validation and an end-of-text check, chunk IDs like `file.txt_0`, and the question "Which company did Databricks acquire?" |
| `data/news_articles/` | `data/new_articles/` | Same 21 files. The folder is renamed to match the book. |
| `chroma/chroma_persist.py` | `chroma_persist.py` | doc4 is a shorter sentence about Redmond. |
| `chroma/chroma_openai_emb.py` | `chroma_openai_emb.py` | The book uses an in-memory client and the three greetings. The course uses a persistent client, 12 documents and the collection `my_story_openai`. |
| `chunking/semantic_chunking.py` | `chunking/semantic_chunking.py` | The book's guide is shorter. The book uses `semantic_split()` instead of `SemanticChunker`, and `keep_separator="end"` on the recursive splitter. |
| `chunking/prod_ready.py` | `chunking/prod_ready.py` | The book creates the embeddings inside the `try` block, so the recursive path works without an API key. Its fallback uses the comparison's settings (400 characters, the same separators, `keep_separator="end"`). |
| `hybrid_search/hybrid_search.py` | `hybrid_search/prod_hybrid_search.py` | Same six documents and five queries. The book uses `rank_bm25` with a lowercasing tokenizer instead of `BM25Retriever`, drops zero-score BM25 results, and counts RRF ranks from 1 (the course counts from 0). |
| `pinecone_intro.py` | `pinecone_intro.py` | The book adds `load_dotenv()`, a `has_index()` check so the script can be rerun, the upsert and the filtered query. The course script only creates the index (named `quickstarts`). |
| `pinecone_db_llm_lang_chain.py` | `pinecone_db_llm_lang_chain.py` | The book uses `load_documents()`, `./data/news_articles`, the index `news-articles`, and the Pinecone client directly (`embed_documents()` + `index.upsert()` with stable IDs) instead of `PineconeVectorStore`. The retriever is a `RunnableLambda` around `search()`. |
| `pg_vector_section/1-setup/01_docker_setup.sh` | `pg_vector_section/1-setup/01_docker_setup.sh` | The book uses PostgreSQL 18 (`pg18`) instead of 16, stops if `docker run` fails, and waits for `pg_isready` (up to 30 s) instead of `sleep 3`. |
| `pg_vector_section/1-setup/02_basic_connection.py` | `pg_vector_section/1-setup/02_basic_connection.py` | The book selects `extversion` by name. The course prints `result[4]` from `SELECT *`, which is the Boolean `extrelocatable` column, not the version. |
| `pg_vector_section/2-creating-querying/02_insert_vectors.py` | `pg_vector_section/2-creating-querying/02_insert_vectors.py` | The book makes `content` unique and inserts with `ON CONFLICT (content) DO UPDATE`, so a rerun keeps 8 rows. The course appends 8 more rows on every run. |
| `pg_vector_section/2-creating-querying/03_similarity_search.py` | `pg_vector_section/2-creating-querying/03_similarity_search.py` | The book runs all three measures on the same question and labels each value (similarity, distance, inner product). The course runs cosine only and prints every value as "Score". |
| `pg_vector_section/2-creating-querying/04_metadata_filtering.py` | `pg_vector_section/2-creating-querying/04_metadata_filtering.py` | The book passes the day count with `make_interval(days => %s)`. The course writes `INTERVAL '%s days'`, which works only because psycopg2 leaves integers unquoted. |
| `pg_vector_section/4-indexes/` | `pg_vector_section/4-indexes/` | The book builds the indexes on a 10,000-row `sample_vectors` table and measures recall against exact search. The course builds them on the 8-row `documents` table, where PostgreSQL never uses them, and times queries without measuring recall. |
| `pg_vector_section/5-langchain/` | `pg_vector_section/5-langchain/` | The book adds the documents with fixed IDs, so reruns do not duplicate them. It labels scores as cosine distances and filters on categories that exist in the LangChain collection. The course adds a new copy of every document on each run, and filters on `database` and `indexes`, which return nothing. |
| `pg_vector_section/6-supabase/01_supabase_connection.py` | `pg_vector_section/6-supabase/01_supabase_connection.py` | The book requires `SUPABASE_DATABASE_URL`, checks the connection before opening PGVector, and adds `--keep`. The course falls back to local PostgreSQL, reports connection failures as "Failed to create vector extension", and always deletes the test document. |
| `pg_vector_section/6-supabase/03_production_example.py` | `pg_vector_section/6-supabase/03_production_example.py` | The book applies `min_similarity`, reports similarity rather than cosine distance, adds documents with fixed IDs, and answers from the same passages it lists as sources. The course declares `min_similarity` without using it, labels distances as similarity, duplicates documents on every run, and retrieves separately for the answer and for the sources. |
