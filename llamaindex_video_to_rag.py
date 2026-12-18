"""Video file -> transcript and scenes -> LlamaIndex Documents -> VectorStoreIndex -> one query.

    python llamaindex_video_to_rag.py                       # the 24-second sample clip
    python llamaindex_video_to_rag.py https://.../clip.mp4  # your own direct video link

Needs APIFY_TOKEN in the environment. $0.05 on the sample clip, billed by Apify.

The run is started with apify-client so it can carry a charge cap and its status can be checked.
The ApifyActor reader from the same package does both steps in one call, but takes neither.
"""
from __future__ import annotations

import sys

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.apify import ApifyDataset

from common import (ACTOR_ID, MAX_CHARGE_USD, QUESTION, RUN_TIMEOUT_SECS, apify_client, apify_token,
                    field, printable, run_input, video_url_from_argv)
from toy_embeddings import hash_vector

UNTRUSTED_KEYS = ["source_url", "status", "error"]


class LocalHashEmbedding(BaseEmbedding):
    """No-key stand-in. Replace with a real embedding model before judging result quality."""

    def _get_query_embedding(self, query: str) -> list[float]:
        return hash_vector(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return hash_vector(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return hash_vector(query)


def to_document(row: dict) -> Document:
    """One dataset row -> one Document. A failed row has no llmText and no per-minute charge."""
    return Document(
        text=row.get("llmText") or "",
        metadata={
            "source_url": field(row.get("sourceUrl") or row.get("url")),
            "duration_seconds": row.get("durationSeconds"),
            "scene_count": row.get("sceneCount"),
            "status": field(row.get("status")),
            "error": field(row.get("error")),
        },
        # LlamaIndex adds metadata to the text it embeds and sends to a model, and SentenceSplitter
        # refuses a node whose metadata is longer than the chunk. The link, status and error are
        # run text of any length, so they stay on the node for you to read and are kept out of both.
        excluded_embed_metadata_keys=UNTRUSTED_KEYS,
        excluded_llm_metadata_keys=UNTRUSTED_KEYS,
    )


def main() -> None:
    token = apify_token()
    run = apify_client(token).actor(ACTOR_ID).call(
        run_input=run_input(video_url_from_argv()),
        max_total_charge_usd=MAX_CHARGE_USD,
        timeout_secs=RUN_TIMEOUT_SECS,
    )
    if not run or run.get("status") != "SUCCEEDED":
        sys.exit(f"Actor run did not succeed: {run and run.get('status')}")
    print(f"Actor run {run['id']} {run['status']}")

    all_docs = ApifyDataset(token).load_data(
        dataset_id=run["defaultDatasetId"],
        dataset_mapping_function=to_document,
    )
    for d in all_docs:
        if not d.text.strip():
            print(printable(f"  skipped {d.metadata['source_url']}: {d.metadata['status']} {d.metadata['error']}"))
    docs = [d for d in all_docs if d.text.strip()]
    if not docs:
        sys.exit("No video came back usable, so there is nothing to index.")
    print(f"{len(docs)} video document(s)")
    for d in docs:
        print("  metadata:", printable({k: v for k, v in d.metadata.items() if k != "error"}))

    index = VectorStoreIndex.from_documents(
        docs,
        embed_model=LocalHashEmbedding(),
        transformations=[SentenceSplitter(chunk_size=256, chunk_overlap=32)],
    )
    print(f"{len(index.docstore.docs)} node(s) in the index")

    # A retriever needs no LLM. For answers, use index.as_query_engine(llm=...) with your own model.
    print(f"\nQuery: {QUESTION}")
    for hit in index.as_retriever(similarity_top_k=2).retrieve(QUESTION):
        snippet = " ".join(hit.node.get_content().split())[:300]
        print(printable(f"  score {hit.score:.3f}  {hit.node.metadata['source_url']}\n    {snippet}"))


if __name__ == "__main__":
    main()
