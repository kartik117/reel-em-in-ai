from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="REELEMIN_", env_file=".env")

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "reelemin-dev"

    chroma_host: str = "localhost"
    chroma_port: int = 8000
    chroma_collection: str = "regulations"

    # Resolved relative to cwd, not __file__ -- see PNWater and
    # IntelliPatch (sibling projects) for why: Path(__file__).resolve()
    # .parents[N] finds the repo root from a source checkout but
    # resolves to somewhere under site-packages once pip install-ed.
    raw_regulations_dir: str = "data/raw_regulations"

    chunk_size_chars: int = 800
    chunk_overlap_chars: int = 150
    retrieval_top_k: int = 8

    # Empty by default: answer synthesis falls back to an extractive
    # answer (the retrieved passages themselves) when no key is
    # configured. Never required for the app to start.
    google_api_key: str = ""


settings = Settings()
