"""
Data loading and preprocessing utilities
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import pandas as pd
import numpy as np
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Cargador de documentos legales"""
    
    def __init__(self, max_seq_length: int = 512):
        self.max_seq_length = max_seq_length
    
    def load_jsonl(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Carga datos desde archivo JSONL
        
        Args:
            file_path: Ruta al archivo JSONL
            
        Returns:
            Lista de diccionarios
        """
        documents = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    documents.append(json.loads(line))
        
        logger.info(f"Cargados {len(documents)} documentos de {file_path}")
        return documents
    
    def load_csv(self, file_path: str) -> pd.DataFrame:
        """
        Carga datos desde archivo CSV
        
        Args:
            file_path: Ruta al archivo CSV
            
        Returns:
            DataFrame
        """
        df = pd.read_csv(file_path, encoding='utf-8')
        logger.info(f"Cargados {len(df)} registros de {file_path}")
        return df
    
    def save_jsonl(self, documents: List[Dict], output_path: str):
        """
        Guarda documentos en formato JSONL
        
        Args:
            documents: Lista de documentos
            output_path: Ruta de salida
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            for doc in documents:
                f.write(json.dumps(doc, ensure_ascii=False) + '\n')
        
        logger.info(f"Guardados {len(documents)} documentos en {output_path}")
    
    def truncate_text(self, text: str, max_length: int = None) -> str:
        """
        Trunca texto a máxima longitud
        
        Args:
            text: Texto a truncar
            max_length: Máxima longitud (por defecto max_seq_length)
            
        Returns:
            Texto truncado
        """
        if max_length is None:
            max_length = self.max_seq_length
        
        if len(text) > max_length:
            return text[:max_length]
        return text


class DatasetProcessor:
    """Procesador de datasets para fine-tuning"""
    
    def __init__(self, loader: DocumentLoader):
        self.loader = loader
    
    def prepare_classification_data(
        self,
        documents: List[Dict],
        label_key: str = "classification"
    ) -> List[Dict]:
        """
        Prepara datos para tarea de clasificación
        
        Args:
            documents: Documentos cargados
            label_key: Clave del label en el documento
            
        Returns:
            Documentos formateados para clasificación
        """
        processed = []
        
        for doc in tqdm(documents, desc="Procesando para clasificación"):
            if "text" not in doc or label_key not in doc:
                logger.warning(f"Documento {doc.get('id', '?')} no tiene campos requeridos")
                continue
            
            processed.append({
                "id": doc.get("id", ""),
                "text": self.loader.truncate_text(doc["text"]),
                "label": doc[label_key],
                "label_id": self._get_label_id(doc[label_key])
            })
        
        logger.info(f"Preparados {len(processed)} documentos para clasificación")
        return processed
    
    def prepare_ner_data(
        self,
        documents: List[Dict],
        entity_key: str = "entities"
    ) -> List[Dict]:
        """
        Prepara datos para tarea de NER (Named Entity Recognition)
        
        Args:
            documents: Documentos cargados
            entity_key: Clave de entidades en el documento
            
        Returns:
            Documentos formateados para NER
        """
        processed = []
        
        for doc in tqdm(documents, desc="Procesando para NER"):
            if "text" not in doc or entity_key not in doc:
                logger.warning(f"Documento {doc.get('id', '?')} no tiene campos requeridos")
                continue
            
            # Validar que las entidades tengan las claves requeridas
            entities = []
            for entity in doc[entity_key]:
                if all(k in entity for k in ["text", "type", "start", "end"]):
                    entities.append(entity)
            
            processed.append({
                "id": doc.get("id", ""),
                "text": self.loader.truncate_text(doc["text"]),
                "entities": entities,
                "tokens": doc["text"].split()  # Tokenización simple
            })
        
        logger.info(f"Preparados {len(processed)} documentos para NER")
        return processed
    
    def split_dataset(
        self,
        documents: List[Dict],
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_state: int = 42
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """
        Divide dataset en train/val/test
        
        Args:
            documents: Documentos a dividir
            train_ratio: Proporción de entrenamiento
            val_ratio: Proporción de validación
            test_ratio: Proporción de prueba
            random_state: Seed para reproducibilidad
            
        Returns:
            (train_docs, val_docs, test_docs)
        """
        np.random.seed(random_state)
        
        indices = np.random.permutation(len(documents))
        
        train_end = int(len(documents) * train_ratio)
        val_end = train_end + int(len(documents) * val_ratio)
        
        train_docs = [documents[i] for i in indices[:train_end]]
        val_docs = [documents[i] for i in indices[train_end:val_end]]
        test_docs = [documents[i] for i in indices[val_end:]]
        
        logger.info(f"Dataset dividido: {len(train_docs)} train, {len(val_docs)} val, {len(test_docs)} test")
        
        return train_docs, val_docs, test_docs
    
    def _get_label_id(self, label: Any) -> int:
        """
        Convierte label a ID numérico
        
        Args:
            label: Label (str o dict)
            
        Returns:
            ID numérico
        """
        if isinstance(label, int):
            return label
        elif isinstance(label, str):
            return hash(label) % 1000
        elif isinstance(label, dict):
            return hash(json.dumps(label, sort_keys=True)) % 1000
        else:
            return 0
    
    def get_entity_types(self, documents: List[Dict], entity_key: str = "entities") -> set:
        """
        Extrae tipos de entidades únicos
        
        Args:
            documents: Documentos procesados
            entity_key: Clave de entidades
            
        Returns:
            Set de tipos de entidades
        """
        entity_types = set()
        
        for doc in documents:
            if entity_key in doc:
                for entity in doc[entity_key]:
                    if "type" in entity:
                        entity_types.add(entity["type"])
        
        logger.info(f"Encontrados {len(entity_types)} tipos de entidades: {entity_types}")
        return entity_types


class SentencePairGenerator:
    """Generador de pares de oraciones para fine-tuning siamés"""
    
    def __init__(self, documents: List[Dict]):
        self.documents = documents
    
    def generate_pairs(
        self,
        positive_pairs: int = 1,
        negative_pairs: int = 1
    ) -> List[Dict]:
        """
        Genera pares de oraciones (positivos y negativos)
        
        Args:
            positive_pairs: Número de pares positivos por documento
            negative_pairs: Número de pares negativos por documento
            
        Returns:
            Lista de pares
        """
        pairs = []
        
        for i, doc in enumerate(tqdm(self.documents, desc="Generando pares")):
            text = doc.get("text", "")
            label = doc.get("label", "")
            
            # Pares positivos (mismo label)
            positive_docs = [d for d in self.documents if d.get("label") == label and d.get("id") != doc.get("id")]
            for j in range(min(positive_pairs, len(positive_docs))):
                pairs.append({
                    "text1": text,
                    "text2": positive_docs[j].get("text", ""),
                    "label": 1  # Positivo
                })
            
            # Pares negativos (diferente label)
            negative_docs = [d for d in self.documents if d.get("label") != label]
            for j in range(min(negative_pairs, len(negative_docs))):
                pairs.append({
                    "text1": text,
                    "text2": negative_docs[j].get("text", ""),
                    "label": 0  # Negativo
                })
        
        logger.info(f"Generados {len(pairs)} pares de entrenamiento")
        return pairs


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # Ejemplo de uso
    loader = DocumentLoader()
    processor = DatasetProcessor(loader)
    
    print("DocumentLoader e DatasetProcessor cargados correctamente")
