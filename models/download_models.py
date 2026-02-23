import os
import logging
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModel

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Directorio donde se guardarán los modelos
MODELS_DIR = os.path.dirname(os.path.abspath(__file__))

# Diccionario de modelos a descargar
# Diccionario optimizado para AKS (Solo CPU) - Febrero 2026
MODELS = {
    # CLASIFICACIÓN Y CONTEXTO LARGO (Jina v5)
    # El modelo nano (239M) es ideal para CPU. La variante '-classification' 
    # incluye el adaptador LoRA optimizado para separar categorías.
    "jina_nano_cls": "jinaai/jina-embeddings-v5-text-nano-classification",
    
    # CLASIFICACIÓN GENERAL (DistilBERT)
    # DistilBERT es un modelo ligero y rápido para tareas de clasificación general.
    # Aunque no es específico para español, su velocidad lo hace útil para tareas de clasificación rápida.
    "distilbert_classification": "distilbert-base-uncased",

    # CLASIFICACIÓN LEGAL ESPECIALIZADA (Español)
    # Modelo entrenado específicamente con leyes y decretos en español.
    # Es mucho más preciso para jerarquía normativa que un BERT genérico.
    "legal_bert_es": "mrm8488/bert-legal-base-es", 
    
    # RECONOCIMIENTO DE ENTIDADES (NER) - LIGERO Y PRECISO
    # BETO es el BERT optimizado para español. Esta versión NER es 
    # significativamente mejor que la multilingüe para detectar instituciones y leyes.
    "beto_ner": "dccuchile/bert-base-spanish-wwm-cased-ner",

    # OPCIÓN ULTRA-LIGERA (Para baja latencia en CPU)
    # Si la CPU del AKS está muy saturada, este modelo de 18M de parámetros
    # es extremadamente rápido para tareas simples de clasificación.
    "fast_spanish_tiny": "jalbarracin/T5-spanish-efficient-tiny",
}

def download_model(model_name: str, model_id: str) -> None:
    """
    Descarga un modelo de Hugging Face al directorio local.
    
    Args:
        model_name: Nombre identificador del modelo
        model_id: ID del repositorio en Hugging Face
    """
    logger.info(f"Iniciando proceso de descarga para: {model_name}")
    model_path = os.path.join(MODELS_DIR, model_name)
    
    # Fase 1: Verificar si el modelo ya existe
    if os.path.exists(model_path):
        logger.info(f"Modelo {model_name} ya existe en {model_path}")
        return
    
    # Fase 2: Descargar modelo
    logger.info(f"Descargando modelo {model_name} desde {model_id}...")
    try:
        snapshot_download(
            repo_id=model_id,
            local_dir=model_path,
            local_dir_use_symlinks=False,
        )
        logger.info(f"Descarga completada exitosamente para {model_name}")
    except Exception as e:
        logger.error(f"Error al descargar {model_name}: {str(e)}")

def download_all_models() -> None:
    """
    Descarga todos los modelos definidos en el diccionario MODELS.
    
    Fases:
        1. Crear directorio de destino
        2. Iterar sobre cada modelo
        3. Descargar cada modelo
        4. Reportar resultado final
    """
    # Fase 1: Inicializar directorios
    logger.info(f"Creando directorio base en: {MODELS_DIR}")
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Fase 2: Obtener cantidad de modelos
    total_models = len(MODELS)
    logger.info(f"Total de modelos a procesar: {total_models}")
    
    # Fase 3: Descargar modelos
    logger.info("="*50)
    logger.info("Iniciando descarga de todos los modelos")
    logger.info("="*50)
    
    for idx, (model_name, model_id) in enumerate(MODELS.items(), 1):
        logger.info(f"[{idx}/{total_models}] Procesando {model_name}")
        download_model(model_name, model_id)
    
    # Fase 4: Completar proceso
    logger.info("="*50)
    logger.info("Proceso de descarga completado")
    logger.info("="*50)

if __name__ == "__main__":
    logger.info("Iniciando script de descarga de modelos")
    download_all_models()
    logger.info("Script finalizado")