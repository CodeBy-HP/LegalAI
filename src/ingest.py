from src.config import Settings
from src.retrieval import ingest_documents_to_pinecone


def main() -> None:
    settings = Settings.from_env()
    settings.validate()
    ingest_documents_to_pinecone(settings)
    print(
        "Ingestion complete. Documents are upserted to Pinecone "
        f"(index={settings.pinecone_index_name}, namespace={settings.pinecone_namespace})."
    )


if __name__ == "__main__":
    main()
