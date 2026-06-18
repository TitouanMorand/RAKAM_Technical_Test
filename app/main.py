from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.routes.ask import router, set_agent
from app.agent import build_agent

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup: ingest docs and build agent ─────────────────────────
    # build_agent() should:
    #   1. Check if faiss_index/ already exists on disk
    #   2. If yes  → load the persisted index (fast path)
    #   3. If no   → scrape/load docs, chunk, embed, save (slow path)
    #   4. Return a ready BaseAgent with the vector_search tool attached
    agent = await build_agent()
    set_agent(agent)
    print("Agent ready.")
    yield
    # ── Shutdown (nothing to clean up for FAISS) ─────────────────────

app = FastAPI(title="Rakam Docs RAG", version="0.1.0", lifespan=lifespan)
app.include_router(router)

@app.get("/health")
async def health():
    return {"status": "ok"}