from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application and training configuration.

    Values can be overridden from environment variables or a local .env file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: str = Field(default="data")
    models_dir: str = Field(default="models")
    port: int = Field(default=8088)
    log_level: str = Field(default="INFO")

    peak_morning_start: int = Field(default=7)
    peak_morning_end: int = Field(default=10)
    peak_evening_start: int = Field(default=17)
    peak_evening_end: int = Field(default=20)

    ranker_min_samples: int = Field(default=100)

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def models_path(self) -> Path:
        return Path(self.models_dir)


settings = Settings()
