from langchain_community.document_loaders import WebBaseLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

from src.config import Settings


def build_embeddings(settings: Settings) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
    )


def create_index_if_missing(settings: Settings) -> None:
    client = Pinecone(api_key=settings.pinecone_api_key)
    index_name = settings.pinecone_index_name
    indexes = client.list_indexes()
    if hasattr(indexes, "names"):
        existing = set(indexes.names())
    else:
        existing = {
            item.get("name")
            for item in indexes
            if isinstance(item, dict) and item.get("name")
        }
    if index_name in existing:
        return

    client.create_index(
        name=index_name,
        dimension=settings.pinecone_dimension,
        metric=settings.pinecone_metric,
        spec=ServerlessSpec(
            cloud=settings.pinecone_cloud,
            region=settings.pinecone_region,
        ),
    )


def load_and_split_source_docs(settings: Settings):
    docs_nested = [WebBaseLoader(url).load() for url in settings.source_urls]
    docs = [doc for sublist in docs_nested for doc in sublist]
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    return splitter.split_documents(docs)


def ingest_documents_to_pinecone(settings: Settings) -> None:
    create_index_if_missing(settings)
    chunks = load_and_split_source_docs(settings)
    embeddings = build_embeddings(settings)
    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=settings.pinecone_index_name,
        namespace=settings.pinecone_namespace,
    )


def build_retriever(settings: Settings):
    create_index_if_missing(settings)
    embeddings = build_embeddings(settings)
    vectorstore = PineconeVectorStore(
        index_name=settings.pinecone_index_name,
        embedding=embeddings,
        namespace=settings.pinecone_namespace,
    )
    return vectorstore.as_retriever(search_kwargs={"k": settings.retrieval_k})


def web_results_to_documents(results: list[dict]) -> list[str]:
    documents = []
    for item in results:
        content = item.get("content", "")
        if content:
            documents.append(content)
    return documents
