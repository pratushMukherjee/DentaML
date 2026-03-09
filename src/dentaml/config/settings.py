"""Application settings loaded from environment."""

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """DentaML configuration."""

    # Paths
    project_root: Path = Path(__file__).resolve().parents[3]
    claims_csv_path: str = "data/claims/synthetic_claims.csv"
    providers_json_path: str = "data/claims/providers.json"
    model_dir: str = "models"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Streamlit
    streamlit_port: int = 8501

    model_config = {"env_file": ".env", "extra": "ignore"}

    @property
    def claims_csv(self) -> Path:
        return self.project_root / self.claims_csv_path

    @property
    def providers_json(self) -> Path:
        return self.project_root / self.providers_json_path

    @property
    def models_path(self) -> Path:
        return self.project_root / self.model_dir


settings = Settings()
