import json
import os
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

from src.config import Settings


def build_embeddings(settings: Settings) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=settings.embedding_model)


def load_pdf_paths(pdf_dir: str) -> list[Path]:
    base = Path(pdf_dir)
    if not base.exists():
        return []
    return sorted(base.glob("*.pdf"))


def normalize_name(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9-]+", "-", value)
    value = re.sub(r"-{2,}", "-", value).strip("-")
    return value


def make_index_name(settings: Settings, pdf_stem: str) -> str:
    # Pinecone index names are lowercase, alnum + hyphen, max length 45.
    prefix = normalize_name(settings.pinecone_index_prefix) or "legal"
    name = normalize_name(pdf_stem) or "document"
    full = f"{prefix}-{name}"
    return full[:45].strip("-")


def pinecone_client(settings: Settings) -> Pinecone:
    return Pinecone(api_key=settings.pinecone_api_key)


def get_existing_indexes(settings: Settings) -> set[str]:
    client = pinecone_client(settings)
    indexes = client.list_indexes()
    if hasattr(indexes, "names"):
        return set(indexes.names())
    names = set()
    for item in indexes:
        if isinstance(item, dict) and item.get("name"):
            names.add(item["name"])
    return names


def create_index_if_missing(settings: Settings, index_name: str) -> None:
    if index_name in get_existing_indexes(settings):
        return
    pinecone_client(settings).create_index(
        name=index_name,
        dimension=settings.pinecone_dimension,
        metric=settings.pinecone_metric,
        spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
    )


def split_pdf(settings: Settings, pdf_path: Path):
    pages = PyPDFLoader(str(pdf_path)).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(pages)
    source_key = pdf_path.stem
    for i, chunk in enumerate(chunks):
        chunk.metadata["source_key"] = source_key
        chunk.metadata["pdf_name"] = pdf_path.name
        chunk.metadata["chunk_id"] = i
    return chunks


def save_index_map(index_map: dict[str, str], path: str) -> None:
    folder = Path(path).parent
    folder.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(index_map, f, indent=2, ensure_ascii=False)


def load_index_map(path: str) -> dict[str, str]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return {str(k): str(v) for k, v in data.items()}
    return {}


def ingest_legal_pdfs(settings: Settings) -> dict[str, str]:
    pdf_paths = load_pdf_paths(settings.legal_pdf_dir)
    if not pdf_paths:
        raise ValueError(f"No PDF files found in: {settings.legal_pdf_dir}")

    embeddings = build_embeddings(settings)
    index_map = load_index_map(settings.index_map_path)

    for pdf_path in pdf_paths:
        source_key = pdf_path.stem
        index_name = make_index_name(settings, source_key)
        if not settings.force_reingest and source_key in index_map:
            continue
        create_index_if_missing(settings, index_name)

        chunks = split_pdf(settings, pdf_path)
        PineconeVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            index_name=index_name,
            namespace=settings.pinecone_namespace,
        )
        index_map[source_key] = index_name

    save_index_map(index_map, settings.index_map_path)
    return index_map


def build_retriever_for_index(settings: Settings, index_name: str):
    embeddings = build_embeddings(settings)
    vectorstore = PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings,
        namespace=settings.pinecone_namespace,
    )
    return vectorstore.as_retriever(search_kwargs={"k": settings.retrieval_k})
