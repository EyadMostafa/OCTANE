"""
config.py

A robust, hierarchical configuration system.
Loading Priority:
1. Environment Variables (system or .env) - Highest Priority
2. config.yaml - Project-specific settings
3. Pydantic Model Defaults - Hardcoded fallbacks
"""
from __future__ import annotations

import os
import yaml
import logging
import warnings
from pathlib import Path
from typing import Literal, Union, Any, Dict
from dotenv import load_dotenv, find_dotenv
from pydantic import BaseModel, Field, ValidationError, computed_field, model_validator

PROJECT_ENV_PREFIX = "OCTANE_"
DEFAULT_CONFIG_FILE = "./config.yaml"

load_dotenv(find_dotenv(usecwd=True), override=False)
logger = logging.getLogger(__name__)

# --- HELPER FUNCTIONS ---

def get_project_root() -> Path:
    """Returns the absolute path to the project's root directory."""
    return Path(__file__).resolve().parents[2]

def deep_merge(source: Dict[str, Any], destination: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merges a source dict into a destination dict.
    """
    for key, value in source.items():
        if isinstance(value, dict) and key in destination and isinstance(destination[key], dict):
            destination[key] = deep_merge(value, destination[key])
        else:
            destination[key] = value
    return destination

def clean_env_value(value: str | None) -> str | None:
    """Helper to treat empty strings or 'None' strings as actual None."""
    return value if value not in ("", "None", None) else None

# --- PYDANTIC MODELS: CONFIGURATION SCHEMA ---

class GeneralSettings(BaseModel):
    debug: bool = Field(False, description="Enable verbose debug logging.")
    log_level: str = Field("INFO", description="Logging level (DEBUG, INFO, WARNING, ERROR).")
    suppress_user_warnings: bool = Field(True, description="Globally suppress user warnings.")

class DataSettings(BaseModel):
    project_root: Path = Field(default_factory=get_project_root)
    data_dir: str | Path | None = None

    @model_validator(mode="after")
    def set_data_dir(self):
        if self.data_dir is None:
            self.data_dir = self.project_root / "data"
        return self
    
    # ---- DATASETS ROOTS ----

    @computed_field
    @property
    def fights_dataset(self) -> Path:
        return self.data_dir / "fights_dataset"

    # ---- SUBDIRECTORIES ----

    @computed_field
    @property
    def fights_metadata(self) -> Path:
        return self.fights_dataset / "metadata"

    @computed_field
    @property
    def fights(self) -> Path:
        return self.fights_dataset / "fights"

    @computed_field
    @property
    def clips(self) -> Path:
        return self.fights_dataset / "clips"

    @computed_field
    @property
    def rounds(self) -> Path:
        return self.fights_dataset / "rounds"

    @computed_field
    @property
    def pose_finetune(self) -> Path:
        return self.fights_dataset / "pose_finetune"


# Main Configuration Entry Point
class OctaneConfig(BaseModel):
    """The main configuration object, bringing all settings together."""
    general: GeneralSettings = Field(default_factory=GeneralSettings)
    dataset_settings: DataSettings = Field(default_factory=DataSettings)

# --- LOGGING SETUP ---

def setup_logging(config: OctaneConfig):
    """Configures the root logger based on the loaded settings."""
    root_logger = logging.getLogger()
    
    # Set level
    log_level_str = config.general.log_level.upper()
    log_level = getattr(logging, log_level_str, logging.INFO)
    root_logger.setLevel(log_level)

    # Avoid adding duplicate handlers if re-initialized
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)-8s] [%(name)s] --- %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)

    logger.debug(f"Logger initialized. Level: {log_level_str}")

# --- ENV VAR MAPPING ---

def load_environment_variables() -> Dict[str, Any]:
    """
    Manually maps environment variables to the config structure.
    This allows flat env vars (APP_DEBUG) to map to nested config (general.debug).
    """
    # Helper to shorten the getenv call
    def get(key): return clean_env_value(os.getenv(f"{PROJECT_ENV_PREFIX}{key}"))

    # Define your mapping here. This mimics the structure of OctaneConfig.
    mapping = {
        "general": {
            "debug": get("DEBUG"),
            "log_level": get("LOG_LEVEL"),
            "suppress_user_warnings": get("SUPPRESS_WARNINGS"),
        },
        "data_settings": {
            "data_dir": get("DATA_DIR")
        }
    }

    # Recursive cleanup to remove None values so they don't overwrite defaults
    def clean_nested_dict(d):
        if not isinstance(d, dict): return d
        clean_d = {}
        for k, v in d.items():
            if isinstance(v, dict):
                nested = clean_nested_dict(v)
                if nested: clean_d[k] = nested
            elif v is not None:
                clean_d[k] = v
        return clean_d

    return clean_nested_dict(mapping)

# --- THE UNIFIED LOADER ---

def load_config(path: str | Path | None = None) -> OctaneConfig:
    """
    Loads configuration from YAML and environment variables, 
    providing defaults for missing values.
    """
    # A temporary basic logger to catch early messages logged before logger initialization via setup_logging.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] [%(name)s] %(message)s")

    # Determine config path
    if path:
        config_path = Path(path)
    else:
        config_path = get_project_root() / "src/config" / DEFAULT_CONFIG_FILE

    # Start with Pydantic Defaults
    final_config_dict = OctaneConfig().model_dump()

    # Merge YAML (if exists)
    try:
        if config_path.exists():
            with open(config_path, 'r') as f:
                yaml_config = yaml.safe_load(f)
                if isinstance(yaml_config, dict):
                    final_config_dict = deep_merge(yaml_config, final_config_dict)
                    logger.info(f"Loaded configuration from {config_path}")
        else:
            logger.warning(f"Config file at {config_path} is malformed. Using defaults.")
    except FileNotFoundError:
        logger.info(f"Config file not found at {config_path}. Using defaults.")
    except Exception as e:
        logger.error(f"Error reading YAML config: {e}. Using defaults.")

    # Merge Environment Variables (Highest Priority)
    env_vars = load_environment_variables()
    final_config_dict = deep_merge(env_vars, final_config_dict)

    # Validate and Return
    try:
        config = OctaneConfig(**final_config_dict)

        setup_logging(config)
        if config.general.suppress_user_warnings:
            warnings.filterwarnings("ignore", category=UserWarning)

        return config
    
    except ValidationError as e:
        # Fallback mechanism if env vars or yaml are invalid
        logger.warning(f"CRITICAL: Configuration validation failed: {e}. Falling back to safe defaults.")
        fallback_config = OctaneConfig()
        setup_logging(fallback_config)
        return fallback_config
    
config = load_config()