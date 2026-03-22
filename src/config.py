"""Configuration management for medical record tension detector.

Loads configuration from config/*.yaml files and .env files.
Provides a unified config object used across all modules.
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)

# Default config directory relative to project root
DEFAULT_CONFIG_DIR = Path(__file__).parent.parent / "config"


@dataclass
class LLMConfig:
    """LLM-related configuration."""
    model: str = "gpt-4o-mini"
    temperature: float = 0.1
    max_tokens: int = 2048
    base_url: str = ""  # Empty = official OpenAI, set for proxies
    api_key: str = ""


@dataclass
class AnalysisSettingsConfig:
    """Analysis pipeline settings."""
    default_llm_model: str = "gpt-4o-mini"
    default_temperature: float = 0.1
    max_workers: int = 5
    default_time_window_hours: int = 72
    enable_llm_detection_by_default: bool = True
    analysis_timeout_seconds: float = 300.0
    llm_confidence_threshold: float = 0.7


@dataclass
class APIConfig:
    """API server configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False


@dataclass
class BatchConfig:
    """Batch analysis configuration."""
    max_patients_per_request: int = 100
    max_concurrent_patients: int = 10


@dataclass
class PathsConfig:
    """File path configuration."""
    rules_config: str = "config/contradiction_rules.yaml"
    thresholds_config: str = "config/tension_thresholds.yaml"
    data_dir: str = "data"


@dataclass
class AppConfig:
    """Main application configuration.

    Aggregates all configuration sections and provides
    a single access point for all settings.
    """
    llm: LLMConfig = field(default_factory=LLMConfig)
    analysis: AnalysisSettingsConfig = field(default_factory=AnalysisSettingsConfig)
    api: APIConfig = field(default_factory=APIConfig)
    batch: BatchConfig = field(default_factory=BatchConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    log_level: str = "INFO"

    # Raw data loaded from YAML (for custom user configs)
    _raw_rules: Optional[dict] = field(default=None, repr=False)
    _raw_thresholds: Optional[dict] = field(default=None, repr=False)


def _find_project_root(start: Path | None = None) -> Path:
    """Find the project root by looking for config/ or pyproject.toml."""
    if start is None:
        start = Path(__file__).resolve().parent.parent

    for parent in [start] + list(start.parents):
        if (parent / "config").is_dir() or (parent / "pyproject.toml").exists():
            return parent
    return start


def load_yaml_config(file_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        file_path: Path to the YAML file

    Returns:
        Parsed YAML data as a dictionary

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the YAML is invalid
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {file_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML format in {file_path}: expected dict, got {type(data).__name__}")

    return data


def load_api_config(config_dir: Path | None = None) -> APIConfig:
    """Load API configuration from api_config.yaml.

    Args:
        config_dir: Directory containing config files. Defaults to DEFAULT_CONFIG_DIR.

    Returns:
        APIConfig instance
    """
    if config_dir is None:
        config_dir = DEFAULT_CONFIG_DIR

    config_file = config_dir / "api_config.yaml"
    if not config_file.exists():
        logger.debug(f"api_config.yaml not found at {config_file}, using defaults")
        return APIConfig()

    data = load_yaml_config(config_file)

    api_data = data.get("api", {})
    batch_data = data.get("batch", {})
    paths_data = data.get("paths", {})
    analysis_data = data.get("analysis", {})
    llm_data = data.get("llm", {})
    logging_data = data.get("logging", {})

    api_cfg = APIConfig(
        host=api_data.get("host", "0.0.0.0"),
        port=api_data.get("port", 8000),
        reload=api_data.get("reload", False),
    )

    # Update batch config
    batch_cfg = BatchConfig(
        max_patients_per_request=batch_data.get("max_patients_per_request", 100),
        max_concurrent_patients=batch_data.get("max_concurrent_patients", 10),
    )

    # Update paths
    paths_cfg = PathsConfig(
        rules_config=paths_data.get("rules_config", "config/contradiction_rules.yaml"),
        thresholds_config=paths_data.get("thresholds_config", "config/tension_thresholds.yaml"),
        data_dir=paths_data.get("data_dir", "data"),
    )

    # Update analysis settings
    analysis_cfg = AnalysisSettingsConfig(
        default_llm_model=analysis_data.get("default_llm_model", "gpt-4o-mini"),
        default_temperature=analysis_data.get("default_temperature", 0.1),
        max_workers=analysis_data.get("max_workers", 5),
        default_time_window_hours=analysis_data.get("default_time_window_hours", 72),
        enable_llm_detection_by_default=analysis_data.get("enable_llm_detection_by_default", True),
        analysis_timeout_seconds=analysis_data.get("analysis_timeout_seconds", 300.0),
        llm_confidence_threshold=analysis_data.get("llm_confidence_threshold", 0.7),
    )

    # Update LLM config
    llm_cfg = LLMConfig(
        model=llm_data.get("model", "gpt-4o-mini"),
        temperature=llm_data.get("temperature", 0.1),
        max_tokens=llm_data.get("max_tokens", 2048),
        base_url=llm_data.get("base_url", ""),
        api_key=llm_data.get("api_key", ""),
    )

    log_level = logging_data.get("level", "INFO")

    return api_cfg, batch_cfg, paths_cfg, analysis_cfg, llm_cfg, log_level


def load_rules_config(rules_file: str | Path | None = None) -> dict[str, Any]:
    """Load contradiction detection rules from a YAML file.

    Args:
        rules_file: Path to rules YAML file. Defaults to config/contradiction_rules.yaml.

    Returns:
        Parsed rules dictionary
    """
    if rules_file is None:
        rules_file = DEFAULT_CONFIG_DIR / "contradiction_rules.yaml"

    try:
        return load_yaml_config(rules_file)
    except FileNotFoundError:
        logger.warning(f"Rules config not found: {rules_file}, using built-in defaults")
        return {"rules": []}


def load_tension_thresholds_config(thresholds_file: str | Path | None = None) -> dict[str, Any]:
    """Load tension thresholds from a YAML file.

    Args:
        thresholds_file: Path to thresholds YAML file. Defaults to config/tension_thresholds.yaml.

    Returns:
        Parsed thresholds dictionary
    """
    if thresholds_file is None:
        thresholds_file = DEFAULT_CONFIG_DIR / "tension_thresholds.yaml"

    try:
        return load_yaml_config(thresholds_file)
    except FileNotFoundError:
        logger.warning(f"Thresholds config not found: {thresholds_file}, using built-in defaults")
        return {
            "thresholds": {
                "low": {"max_score": 3.0, "label": "低张力", "description": "病历基本一致"},
                "medium": {"max_score": 6.0, "label": "中张力", "description": "存在一定矛盾"},
                "high": {"max_score": 10.0, "label": "高张力", "description": "需要重点审查"},
                "critical": {"max_score": 999.0, "label": "极高张力", "description": "需要立即审查"},
            }
        }


def load_config(
    config_dir: Path | None = None,
    rules_file: str | Path | None = None,
    thresholds_file: str | Path | None = None,
) -> AppConfig:
    """Load the full application configuration.

    This function loads settings from:
    1. config/api_config.yaml (API server, paths, analysis defaults)
    2. config/contradiction_rules.yaml (if rules_file not specified)
    3. config/tension_thresholds.yaml (if thresholds_file not specified)
    4. Environment variables (.env file via python-dotenv)
    5. Function arguments (highest priority)

    Args:
        config_dir: Directory containing config/*.yaml files
        rules_file: Path to custom rules YAML (overrides config_dir)
        thresholds_file: Path to custom thresholds YAML (overrides config_dir)

    Returns:
        AppConfig with all settings loaded
    """
    if config_dir is None:
        config_dir = DEFAULT_CONFIG_DIR

    # Load API config and related settings
    try:
        api_cfg, batch_cfg, paths_cfg, analysis_cfg, llm_cfg, log_level = load_api_config(config_dir)
    except Exception as e:
        logger.warning(f"Failed to load api_config.yaml: {e}, using defaults")
        api_cfg = APIConfig()
        batch_cfg = BatchConfig()
        paths_cfg = PathsConfig()
        analysis_cfg = AnalysisSettingsConfig()
        llm_cfg = LLMConfig()
        log_level = "INFO"

    # Load rules
    try:
        raw_rules = load_rules_config(rules_file if rules_file else None)
    except Exception as e:
        logger.warning(f"Failed to load rules config: {e}")
        raw_rules = {"rules": []}

    # Load thresholds
    try:
        raw_thresholds = load_tension_thresholds_config(thresholds_file if thresholds_file else None)
    except Exception as e:
        logger.warning(f"Failed to load thresholds config: {e}")
        raw_thresholds = {
            "thresholds": {
                "low": {"max_score": 3.0},
                "medium": {"max_score": 6.0},
                "high": {"max_score": 10.0},
                "critical": {"max_score": 999.0},
            }
        }

    return AppConfig(
        llm=llm_cfg,
        analysis=analysis_cfg,
        api=api_cfg,
        batch=batch_cfg,
        paths=paths_cfg,
        log_level=log_level,
        _raw_rules=raw_rules,
        _raw_thresholds=raw_thresholds,
    )


def load_env_config() -> tuple[Optional[str], Optional[str]]:
    """Load LLM configuration from environment variables (.env file).

   优先级: 显式参数 > .env文件 > 环境变量 > 默认值

    Returns:
        Tuple of (api_key, base_url) from environment
    """
    # Try to load .env file
    root = _find_project_root()
    env_path = root / ".env"

    if env_path.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_path)
            logger.debug(f"Loaded .env from {env_path}")
        except ImportError:
            logger.debug("python-dotenv not installed, skipping .env load")
        except Exception as e:
            logger.warning(f"Failed to load .env: {e}")

    api_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL", "")

    return api_key if api_key else None, base_url if base_url else None


def validate_config(config: AppConfig) -> list[str]:
    """Validate the configuration and return a list of warnings.

    This does not raise exceptions — it collects issues that should
    be surfaced to the user.

    Args:
        config: The configuration to validate

    Returns:
        List of warning messages (empty if all OK)
    """
    warnings: list[str] = []

    # Check LLM config
    if not config.llm.api_key and not config.llm.base_url:
        warnings.append("OPENAI_API_KEY not set; LLM features will use mock client")

    # Check paths exist
    root = _find_project_root()
    rules_path = root / config.paths.rules_config
    if not rules_path.exists():
        warnings.append(f"Rules config not found: {rules_path}")

    thresholds_path = root / config.paths.thresholds_config
    if not thresholds_path.exists():
        warnings.append(f"Thresholds config not found: {thresholds_path}")

    # Check analysis settings
    if config.analysis.max_workers < 1:
        warnings.append(f"max_workers should be >= 1, got {config.analysis.max_workers}")

    if not 0.0 <= config.analysis.llm_confidence_threshold <= 1.0:
        warnings.append(
            f"llm_confidence_threshold should be 0.0-1.0, got {config.analysis.llm_confidence_threshold}"
        )

    if config.analysis.default_temperature < 0.0 or config.analysis.default_temperature > 2.0:
        warnings.append(
            f"default_temperature should be 0.0-2.0, got {config.analysis.default_temperature}"
        )

    return warnings


# Global config instance (loaded lazily)
_config_instance: Optional[AppConfig] = None


def get_config(
    config_dir: Path | None = None,
    rules_file: str | Path | None = None,
    thresholds_file: str | Path | None = None,
    reload: bool = False,
) -> AppConfig:
    """Get the global configuration instance.

    The config is loaded once and cached unless reload=True.

    Args:
        config_dir: Optional config directory override
        rules_file: Optional rules file override
        thresholds_file: Optional thresholds file override
        reload: If True, reload config even if already loaded

    Returns:
        AppConfig instance
    """
    global _config_instance

    if _config_instance is None or reload:
        _config_instance = load_config(
            config_dir=config_dir,
            rules_file=rules_file,
            thresholds_file=thresholds_file,
        )

        # Load environment overrides
        env_key, env_base_url = load_env_config()
        if env_key:
            _config_instance.llm.api_key = env_key
        if env_base_url:
            _config_instance.llm.base_url = env_base_url

        # Validate and log warnings
        warnings = validate_config(_config_instance)
        for w in warnings:
            logger.warning(f"Config: {w}")

    return _config_instance


def reset_config() -> None:
    """Reset the global config instance (mainly for testing)."""
    global _config_instance
    _config_instance = None
