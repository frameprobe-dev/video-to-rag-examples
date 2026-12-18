"""Video file -> transcript and scenes -> LangChain Documents -> vector store -> one query.

    python langchain_video_to_rag.py                       # the 24-second sample clip
    python langchain_video_to_rag.py https://.../clip.mp4  # your own direct video link

Needs APIFY_TOKEN in the environment. $0.05 on the sample clip, billed by Apify.
"""
from __future__ import annotations

import sys

from langchain_apify import ApifyDatasetLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common import (ACTOR_ID, MAX_CHARGE_USD, QUESTION, RUN_TIMEOUT_SECS, apify_client, apify_token,
                    field, printable, run_input, video_url_from_argv)
from toy_embeddings import hash_vector


class LocalHashEmbeddings(Embeddings):
    """No-key stand-in. Replace with a real embedding model before judging result quality."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [hash_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return hash_vector(text)


def to_document(row: dict) -> Document:
    """One dataset row -> one Document. llmText is the markdown the Actor writes for this purpose.

    A failed row (bad link, video too long) has no llmText and no per-minute charge. It becomes an
    empty Document and is dropped in main().
    """
    return Document(
        page_content=row.get("llmText") or "",
        metadata={
            "source_url": field(row.get("sourceUrl") or row.get("url")),
            "duration_seconds": row.get("durationSeconds"),
            "scene_count": row.get("sceneCount"),
            "status": field(row.get("status")),
            "error": field(row.get("error")),
        },
    )


def main() -> None:
    token = apify_token()
    video_url = video_url_from_argv()

    run = apify_client(token).actor(ACTOR_ID).call(
        run_input=run_input(video_url),
        max_total_charge_usd=MAX_CHARGE_USD,
        timeout_secs=RUN_TIMEOUT_SECS,
    )
    if not run or run.get("status") != "SUCCEEDED":
        sys.exit(f"Actor run did not succeed: {run and run.get('status')}")
    print(f"Actor run {run['id']} {run['status']}")

    loader = ApifyDatasetLoader(
        dataset_id=run["defaultDatasetId"],
        dataset_mapping_function=to_document,
        apify_api_token=token,
    )
    all_docs = loader.load()
    for d in all_docs:
        if not d.page_content.strip():
            print(printable(f"  skipped {d.metadata['source_url']}: {d.metadata['status']} {d.metadata['error']}"))
    docs = [d for d in all_docs if d.page_content.strip()]
    if not docs:
        sys.exit("No video came back usable, so there is nothing to index.")
    print(f"{len(docs)} video document(s)")
    for d in docs:
        print("  metadata:", printable({k: v for k, v in d.metadata.items() if k != "error"}))

    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(docs)
    print(f"{len(chunks)} chunk(s) after splitting")

    store = InMemoryVectorStore.from_documents(chunks, embedding=LocalHashEmbeddings())
    print(f"\nQuery: {QUESTION}")
    for doc, score in store.similarity_search_with_score(QUESTION, k=2):
        snippet = " ".join(doc.page_content.split())[:300]
        print(printable(f"  score {score:.3f}  {doc.metadata['source_url']}\n    {snippet}"))


if __name__ == "__main__":
    main()
