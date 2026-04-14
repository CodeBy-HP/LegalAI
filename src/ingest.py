from src.config import Settings
from src.retrieval import ingest_legal_pdfs


def main() -> None:
    settings = Settings.from_env()
    settings.validate()
    index_map = ingest_legal_pdfs(settings)
    print(f"Ingestion complete. PDFs indexed: {len(index_map)}")
    for source_key, index_name in index_map.items():
        print(f"{source_key} -> {index_name}")


if __name__ == "__main__":
    main()
