from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator
from functools import lru_cache
from typing import Optional, Dict, Any
import json


class Settings(BaseSettings):
    """Application settings with environment variable loading"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"  # Ignore extra fields from .env
    )

    # OpenAI Configuration
    openai_api_key: str
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"  # Legacy field for backwards compatibility
    embedding_batch_size: int = 100

    # LLM Model Configurations (JSON strings from .env)
    model_config_agent: str = '{"model": "gpt-4o-mini", "temperature": 0.7, "max_tokens": 2000}'
    model_config_supervisor: str = '{"model": "gpt-4o-mini", "temperature": 0.3, "max_tokens": 1500}'
    model_config_judge: str = '{"model": "gpt-4o-mini", "temperature": 0, "max_tokens": 1500}'

    # Vector Store Configuration
    qdrant_path: str = "./data/vector_store"
    collection_name: str = "products"
    vector_size: int = 1536  # text-embedding-3-small dimension

    # Hybrid Search Configuration
    sparse_model: str = "Qdrant/bm25"  # fastembed BM25 model for sparse vectors
    hybrid_fusion_method: str = "rrf"  # Reciprocal Rank Fusion
    hybrid_retrieval_multiplier: int = 3  # Retrieve k*3 before filtering

    # Database Configuration
    database_path: str = "./data/orders.db"

    # Langfuse Configuration (Optional)
    LANGFUSE_PUBLIC_KEY: Optional[str] = None
    LANGFUSE_SECRET_KEY: Optional[str] = None
    LANGFUSE_BASE_URL: str = "https://us.cloud.langfuse.com"

    # API Security Configuration
    allowed_origins: str = "*"  # Comma-separated list of allowed origins for CORS

    # Logging Configuration
    log_level: str = "INFO"

    # Application Constants
    recursion_limit: int = 15  # LangGraph maximum recursion depth
    max_order_quantity: int = 100  # Maximum quantity per order

    # Parsed model configurations (populated by validators)
    _agent_config: Optional[Dict[str, Any]] = None
    _supervisor_config: Optional[Dict[str, Any]] = None
    _judge_config: Optional[Dict[str, Any]] = None

    @field_validator('model_config_agent', 'model_config_supervisor', 'model_config_judge')
    @classmethod
    def validate_json_config(cls, v: str) -> str:
        """Validate that model config is valid JSON

        Validates:
        - Valid JSON format
        - 'model' field is present (required for all models)
        - Either 'temperature' OR 'reasoning_effort' is present (depends on model)

        Note: GPT-4 models use 'temperature', GPT-5 models use 'reasoning_effort'
        """
        try:
            config = json.loads(v)

            # Validate required field: model
            if 'model' not in config:
                raise ValueError("Model config must include 'model' field")

            # Validate that at least one control parameter exists
            # GPT-4 models: temperature
            # GPT-5 models: reasoning_effort
            has_temperature = 'temperature' in config
            has_reasoning_effort = 'reasoning_effort' in config

            if not has_temperature and not has_reasoning_effort:
                raise ValueError(
                    "Model config must include either 'temperature' (GPT-4) or "
                    "'reasoning_effort' (GPT-5) parameter"
                )

            return v
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in model config: {e}")

    def get_agent_config(self) -> Dict[str, Any]:
        """Get parsed agent model configuration

        Returns:
            Dict with model and control parameters
            - GPT-4: model, temperature, max_tokens, etc.
            - GPT-5: model, reasoning_effort, verbosity, max_output_tokens, etc.
        """
        if self._agent_config is None:
            self._agent_config = json.loads(self.model_config_agent)
        return self._agent_config

    def get_supervisor_config(self) -> Dict[str, Any]:
        """Get parsed supervisor model configuration

        Returns:
            Dict with model and control parameters
            - GPT-4: model, temperature, max_tokens, etc.
            - GPT-5: model, reasoning_effort, verbosity, max_output_tokens, etc.
        """
        if self._supervisor_config is None:
            self._supervisor_config = json.loads(self.model_config_supervisor)
        return self._supervisor_config

    def get_judge_config(self) -> Dict[str, Any]:
        """Get parsed judge (evaluator) model configuration

        Returns:
            Dict with model and control parameters
            - GPT-4: model, temperature, max_tokens, etc.
            - GPT-5: model, reasoning_effort, verbosity, max_output_tokens, etc.
        """
        if self._judge_config is None:
            self._judge_config = json.loads(self.model_config_judge)
        return self._judge_config

    def get_llm_params(self, config_name: str = "agent") -> Dict[str, Any]:
        """Get LLM initialization parameters for ChatOpenAI

        Args:
            config_name: One of "agent", "supervisor", "judge"

        Returns:
            Dict with api_key and config parameters ready for ChatOpenAI(**params)

        """
        config_map = {
            "agent": self.get_agent_config(),
            "supervisor": self.get_supervisor_config(),
            "judge": self.get_judge_config()
        }

        if config_name not in config_map:
            raise ValueError(f"Invalid config_name: {config_name}. Must be one of: {list(config_map.keys())}")

        config = config_map[config_name].copy()

        # Add API key
        config['api_key'] = self.openai_api_key

        # Return config directly - all parameters are standard for OpenAI models
        return config

    def has_langfuse(self) -> bool:
        """Check if Langfuse is configured"""
        return bool(self.LANGFUSE_PUBLIC_KEY and self.LANGFUSE_SECRET_KEY)


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()
