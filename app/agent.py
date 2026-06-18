import os
import html
import re
from pathlib import Path
from typing import List
import httpx
from dotenv import load_dotenv
load_dotenv()
import asyncio

# TODO: import BaseAgent from rakam_systems.agents
from rakam_systems_agent import BaseAgent
# TODO: import FAISSVectorStore from rakam_systems.vector_store
# from rakam_systems.vector_store import FAISSVectorStore - not the documentation
from rakam_systems_core.interfaces.tool import ToolComponent
from rakam_systems_vectorstore import Node, NodeMetadata
from rakam_systems_vectorstore.components.vectorstore.faiss_vector_store import FaissStore

INDEX_PATH = "faiss_index"   # matches the volume mount in docker-compose.yml

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

DOC_URLS = [
    "https://rakam-ai.github.io/rakam-systems-docs/introduction/",
    "https://rakam-ai.github.io/rakam-systems-docs/user-guide/getting-started/",
    "https://rakam-ai.github.io/rakam-systems-docs/user-guide/agents/",
    "https://rakam-ai.github.io/rakam-systems-docs/user-guide/vector-stores/",
]

SYSTEM_PROMPT = """
You are a helpful assistant that answers questions about Rakam Systems.

You have access to a vector_search tool that retrieves relevant excerpts
from the official documentation. Always call the tool before answering.
Ground your response exclusively in the retrieved content.
If the documentation does not contain the answer, say so clearly.
"""

def clean_html(raw_html: str) -> str:
    text = re.sub(r"(?is)<script.*?>.*?</script>", " ", raw_html)
    text = re.sub(r"(?is)<style.*?>.*?</style>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap
    return chunks

async def load_docs_as_nodes():

    nodes: List[Node] = []

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client: #I got it from a prompt "Comment faire une requête HTTP"
        for url in DOC_URLS:
            print(f"Loading documentation page: {url}")

            response = await client.get(url)
            response.raise_for_status()

            text = clean_html(response.text)
            chunks = chunk_text(text)

            for position, chunk in enumerate(chunks):
                node = Node(
                    content=chunk,
                    metadata=NodeMetadata(
                        source_file_uuid=url,
                        position=position,
                    ),
                )
                nodes.append(node)

    print(f" {len(nodes)} chunks has been loaded through {len(DOC_URLS)} RS documentation's pages.")
    return nodes


async def build_agent():
    # ── Load or build the FAISS index ────────────────────────────────
    Path(INDEX_PATH).mkdir(parents=True, exist_ok=True)
    index_files = [path for path in Path(INDEX_PATH).iterdir() if path.name != ".gitkeep"]

    all_chunks = []

    if index_files:
        # TODO: load persisted index from disk
        vector_store = FaissStore(
            name="Rakam_docs_store",
            base_index_path=INDEX_PATH,
            embedding_model="Snowflake/snowflake-arctic-embed-m",  # à revoir 
            initialising=False
        )
        print("Loaded existing FAISS index.")

        nodes = await load_docs_as_nodes()
        all_chunks = [node.content for node in nodes]

    else:
        # TODO: load docs, chunk, embed, save
        #   chunk_size=512, overlap=64 (suggested starting point)

        nodes = await load_docs_as_nodes()
        all_chunks = [node.content for node in nodes]

        vector_store = FaissStore(
            name="rakam_docs_store",
            base_index_path=INDEX_PATH,
            embedding_model="Snowflake/snowflake-arctic-embed-m",
            initialising=True,
        ) 

        vector_store.create_collection_from_nodes("rakam_docs", nodes)

        print("Built and saved new FAISS index.")

    # ── Define vector_search tool ─────────────────────────────────────
    async def vector_search(query: str, top_k: int = 8) -> list[str]:
        # TODO: return top_k relevant text chunks from vector_store

        results, _ = vector_store.search(collection_name="rakam_docs", query=query, number=top_k)

        chunks = []
        

        for _, (_, content, dist) in results.items():
            chunks.append(f"[{dist:.4f}] {content}")

        install_terms = ["install", "installation", "setup", "pip"]
        if any(term in query for term in install_terms):
            lexical_matches = []

            for content in all_chunks:
                content_lower = content.lower()

                if (
                    "pip install" in content_lower
                    or "rakam-systems" in content_lower
                    or "openai_api_key" in content_lower
                    or "python 3.10" in content_lower
                ):
                    lexical_matches.append(f"[lexical match]\n{content}")

            chunks = lexical_matches[:5] + chunks

        deduped_chunks = []
        seen = set()

        for chunk in chunks:
            normalized = chunk.strip()

            if normalized and normalized not in seen:
                seen.add(normalized)
                deduped_chunks.append(normalized)
            
        return deduped_chunks[:top_k]

    # ── Instantiate BaseAgent ─────────────────────────────────────────
    # TODO: BaseAgent(name=..., model="openai:gpt-4o",
    #                 system_prompt=SYSTEM_PROMPT, tools=[vector_search])

    vector_search_tool = ToolComponent.from_function(
    function=vector_search,
    name="vector_search",
    description="Search relevant chunks in RS documentation",
    json_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The user question or search query.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of chunks to retrieve.",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    )

    agent = BaseAgent(
        name="rakam_docs_agent",
        model="openai:gpt-4o",
        system_prompt=SYSTEM_PROMPT,
        tools=[vector_search_tool]
        ) 
    
    return agent