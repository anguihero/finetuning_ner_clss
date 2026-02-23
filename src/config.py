"""
Configuración centralizada del proyecto de fine-tuning
"""

import os
from pathlib import Path
import yaml
from typing import Dict, Any
from pydantic import BaseSettings

# Rutas principales
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
DOCS_DIR = PROJECT_ROOT / "docs"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"

# Crear directorios si no existen
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, MLRUNS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    """Configuración del proyecto"""
    
    # Modelo
    BASE_MODEL: str = "jinaai/jina-embeddings-v5-text-nano"
    MODEL_EMBEDDING_DIM: int = 512
    FINE_TUNE_TYPE: str = "siamese"  # siamese, triplet, contrastive
    
    # Entrenamiento
    NUM_EPOCHS: int = 10
    BATCH_SIZE: int = 32
    VAL_BATCH_SIZE: int = 64
    LEARNING_RATE: float = 2e-5
    WARMUP_STEPS: int = 500
    WEIGHT_DECAY: float = 0.01
    MAX_SEQ_LENGTH: int = 512
    
    # Evaluación
    EVALUATION_STEPS: int = 500
    SAVE_STEPS: int = 1000
    EVAL_METRICS: list = ["accuracy", "precision", "recall", "f1", "mrr", "ndcg"]
    
    # Datos
    TRAIN_DATA_PATH: str = str(PROCESSED_DATA_DIR / "train.jsonl")
    VAL_DATA_PATH: str = str(PROCESSED_DATA_DIR / "val.jsonl")
    TEST_DATA_PATH: str = str(PROCESSED_DATA_DIR / "test.jsonl")
    
    # Modelo de salida
    OUTPUT_MODEL_DIR: str = str(MODELS_DIR / "jina-finetuned")
    CHECKPOINT_DIR: str = str(MODELS_DIR / "checkpoints")
    
    # MLflow
    MLFLOW_TRACKING_URI: str = f"file:{MLRUNS_DIR}"
    MLFLOW_EXPERIMENT_NAME: str = "legal-document-classification"
    
    # Dispositivo
    DEVICE: str = "cuda" if os.environ.get("CUDA_AVAILABLE", "false").lower() == "true" else "cpu"
    
    # Seeds
    RANDOM_SEED: int = 42
    
    class Config:
        env_file = str(PROJECT_ROOT / ".env")
        case_sensitive = True


def load_config(config_path: str = None) -> Dict[str, Any]:
    """
    Carga configuración desde archivo YAML
    
    Args:
        config_path: Ruta al archivo config.yaml
        
    Returns:
        Dictionary con configuración
    """
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"
    
    if Path(config_path).exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    return {}


# Instancia global de configuración
settings = Settings()

# Configuración YAML
yaml_config = load_config()

# Configuración de logging
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "INFO",
            "formatter": "standard",
            "stream": "ext://sys.stdout"
        },
        "file": {
            "class": "logging.FileHandler",
            "level": "DEBUG",
            "formatter": "standard",
            "filename": PROJECT_ROOT / "logs" / "finetuning.log"
        }
    },
    "root": {
        "level": "DEBUG",
        "handlers": ["console", "file"]
    }
}

if __name__ == "__main__":
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Data Dir: {DATA_DIR}")
    print(f"Models Dir: {MODELS_DIR}")
    print(f"\nSettings:")
    print(settings.json(indent=2))
