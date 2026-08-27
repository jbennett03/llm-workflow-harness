"""Environment-driven configuration for the orchestration harness."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    secondary_model: str = "gpt-4o-mini"

    database_url: str = "sqlite:///./llm_harness.db"

    cache_ttl_seconds: int = 300
    log_level: str = "INFO"

    @property
    def mock_mode(self) -> bool:
        """Run without calling a real model if no API key is configured."""
        return not self.openai_api_key


settings = Settings()
