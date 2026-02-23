"""
Preprocesamiento de datos NER: Alineación de tokens con etiquetas BIO.

Este módulo transforma datos JSONL con offsets (start, end, label) al formato
requerido para fine-tuning de modelos NER con HuggingFace.

Maneja subword tokenization correctamente, asignando etiquetas B-, I-, O según
la alineación de tokens con las entidades originales.

Uso:
    from src.modules.preprocess_ner import NERPreprocessor
    preprocessor = NERPreprocessor()
    train_data, val_data = preprocessor.process_directory('data/raw')
    preprocessor.save_processed_data(train_data, val_data, 'data/processed')
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional, Set
from collections import defaultdict
import numpy as np

try:
    from transformers import AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

logger = logging.getLogger(__name__)

# ============================================================================
# DEFINICIÓN DE ETIQUETAS BIO COMPLETA
# ============================================================================

ENTITIES = [
    "O",  # 0 - Otros (no es entidad)
    # TITULAR/QUEJOSO
    "B-TITULAR_NOMBRE",  # 1
    "I-TITULAR_NOMBRE",  # 2
    "B-TITULAR_TIPO_ID",  # 3
    "I-TITULAR_TIPO_ID",  # 4
    "B-TITULAR_NUM_ID",  # 5
    "I-TITULAR_NUM_ID",  # 6
    "B-TITULAR_DIRECCION",  # 7
    "I-TITULAR_DIRECCION",  # 8
    "B-TITULAR_EMAIL",  # 9
    "I-TITULAR_EMAIL",  # 10
    "B-TITULAR_REGION",  # 11
    "I-TITULAR_REGION",  # 12
    "B-TITULAR_CIUDAD",  # 13
    "I-TITULAR_CIUDAD",  # 14
    # SUJETO OBLIGADO
    "B-SUJETO_OBLIGADO_NOMBRE",  # 15
    "I-SUJETO_OBLIGADO_NOMBRE",  # 16
    "B-SUJETO_OBLIGADO_TIPO_ID",  # 17
    "I-SUJETO_OBLIGADO_TIPO_ID",  # 18
    "B-SUJETO_OBLIGADO_NUM_ID",  # 19
    "I-SUJETO_OBLIGADO_NUM_ID",  # 20
    # TRÁMITE
    "B-TRAMITE_FECHA_RECLAMO_PREVIO",  # 21
    "I-TRAMITE_FECHA_RECLAMO_PREVIO",  # 22
    "B-TRAMITE_FECHA_QUEJA_SIC",  # 23
    "I-TRAMITE_FECHA_QUEJA_SIC",  # 24
]

# Crear mapeos bidireccionales
LABEL_TO_ID = {label: idx for idx, label in enumerate(ENTITIES)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}

IGNORE_INDEX = -100  # Para tokens especiales que queremos ignorar en la pérdida


class NERPreprocessor:
    """Preprocesador de datos NER con alineación BIO y subword tokenization"""
    
    def __init__(
        self,
        model_name: str = "jinaai/jina-embeddings-v2-base-en",
        max_seq_length: int = 512,
        ignore_index: int = IGNORE_INDEX
    ):
        """
        Inicializa el preprocesador
        
        Args:
            model_name: Nombre del modelo Jina para obtener el tokenizador
            max_seq_length: Longitud máxima de secuencia
            ignore_index: Índice a usar para tokens ignorados
        """
        self.max_seq_length = max_seq_length
        self.ignore_index = ignore_index
        
        if HAS_TRANSFORMERS:
            logger.info(f"Cargando tokenizador de {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        else:
            logger.warning("transformers no disponible, usando tokenizador simple")
            self.tokenizer = None
        
        self.stats = {
            "total_documents": 0,
            "total_entities": 0,
            "total_tokens": 0,
            "documents_too_long": 0,
            "overlapping_entities": 0,
            "unaligned_entities": 0,
        }
    
    def load_jsonl(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Carga datos desde formato JSONL
        
        Args:
            file_path: Ruta al archivo JSONL
            
        Returns:
            Lista de documentos
        """
        documents = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    documents.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.error(f"Error en línea {line_num}: {e}")
                    continue
        
        logger.info(f"Cargados {len(documents)} documentos de {file_path}")
        return documents
    
    def _validate_entities(
        self,
        text: str,
        entities: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """
        Valida y corrige entidades solapadas
        
        Args:
            text: Texto del documento
            entities: Lista de entidades con offsets
            
        Returns:
            (entidades_válidas, lista_de_warnings)
        """
        warnings = []
        valid_entities = []
        
        # Ordenar por inicio
        sorted_entities = sorted(entities, key=lambda x: x['start'])
        
        last_end = 0
        for ent in sorted_entities:
            start, end = ent['start'], ent['end']
            
            # Validar que los índices estén dentro del texto
            if end > len(text):
                warnings.append(f"Entidad {ent['label']} fuera de rango: {start}-{end} (texto: {len(text)})")
                self.stats["unaligned_entities"] += 1
                continue
            
            # Validar que el texto coincida
            entity_text = text[start:end]
            if entity_text != ent['text']:
                warnings.append(f"Mismatch en {ent['label']}: '{entity_text}' != '{ent['text']}'")
                # Corregir el texto
                ent['text'] = entity_text
            
            # Detectar overlaps
            if start < last_end:
                warnings.append(f"Solapamiento detectado: {ent['label']} inicia en {start}, última entidad terminaba en {last_end}")
                self.stats["overlapping_entities"] += 1
                continue
            
            valid_entities.append(ent)
            last_end = end
        
        if warnings:
            logger.debug(f"Validación completada con {len(warnings)} advertencias")
        
        return valid_entities, warnings
    
    def _tokenize_and_align(
        self,
        text: str,
        entities: List[Dict[str, Any]]
    ) -> Tuple[List[str], List[int], List[int]]:
        """
        Tokeniza el texto y alinea las etiquetas BIO con los tokens
        
        Args:
            text: Texto del documento
            entities: Lista de entidades validadas
            
        Returns:
            (tokens, ner_tags, token_spans) donde:
                - tokens: lista de tokens
                - ner_tags: índices numéricos de etiquetas
                - token_spans: tuplas (start, end) de cada token en el texto original
        """
        if self.tokenizer is None:
            # Tokenización simple (por espacios)
            return self._tokenize_simple(text, entities)
        
        # Tokenización con HuggingFace (preservar offsets)
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_seq_length,
            return_offsets_mapping=True,
            padding=False
        )
        
        tokens = self.tokenizer.convert_ids_to_tokens(encoded['input_ids'])
        token_spans = encoded['offset_mapping']  # Lista de (start, end) para cada token
        
        # Crear mapa de entidades: offset -> label
        entity_map = self._create_entity_map(entities)
        
        # Asignar etiquetas a tokens
        ner_tags = []
        is_first_subword = True
        
        for token_idx, (start, end) in enumerate(token_spans):
            token_text = tokens[token_idx]
            
            # Ignorar tokens especiales
            if token_text in ['[CLS]', '[SEP]', '[PAD]', '<s>', '</s>']:
                ner_tags.append(self.ignore_index)
                is_first_subword = True
                continue
            
            # Si el span no tiene mapeo en el texto original, es un token especial
            if start == 0 and end == 0:
                ner_tags.append(self.ignore_index)
                is_first_subword = True
                continue
            
            # Encontrar la entidad que cubre este token
            label_idx = self._get_label_for_span(start, end, entity_map, is_first_subword)
            ner_tags.append(label_idx)
            
            # Actualizar is_first_subword para el siguiente token
            if label_idx != 0 and label_idx != self.ignore_index:  # Si hay etiqueta
                # Si es B-, el siguiente será I- (o diferente entidad)
                # Si es I-, el siguiente sigue siendo I-
                label = ID_TO_LABEL.get(label_idx, 'O')
                is_first_subword = label.startswith('B-')
            else:
                is_first_subword = True
        
        return tokens, ner_tags, token_spans
    
    def _tokenize_simple(
        self,
        text: str,
        entities: List[Dict[str, Any]]
    ) -> Tuple[List[str], List[int], List[int]]:
        """
        Tokenización simple por espacios (fallback)
        
        Args:
            text: Texto del documento
            entities: Lista de entidades
            
        Returns:
            (tokens, ner_tags, token_spans)
        """
        tokens = text.split()
        ner_tags = []
        token_spans = []
        
        # Reconstruir offsets
        current_pos = 0
        entity_map = self._create_entity_map(entities)
        
        for token in tokens:
            # Encontrar la posición del token en el texto
            pos = text.find(token, current_pos)
            if pos == -1:
                pos = current_pos
            
            start, end = pos, pos + len(token)
            token_spans.append((start, end))
            
            # Obtener etiqueta
            label_idx = self._get_label_for_span(start, end, entity_map, is_first=True)
            ner_tags.append(label_idx)
            
            current_pos = end
        
        return tokens, ner_tags, token_spans
    
    def _create_entity_map(self, entities: List[Dict[str, Any]]) -> Dict[Tuple[int, int], str]:
        """
        Crea un mapa de entidades: offset -> label
        
        Args:
            entities: Lista de entidades
            
        Returns:
            Diccionario {(start, end): "B-LABEL"} con las entidades principales
        """
        entity_map = {}
        
        for ent in entities:
            start, end = ent['start'], ent['end']
            label = ent['label']
            
            # Asegurarse de que es B- para el inicio
            if not label.startswith('B-'):
                label = label.replace('I-', 'B-')
            
            entity_map[(start, end)] = label
        
        return entity_map
    
    def _get_label_for_span(
        self,
        start: int,
        end: int,
        entity_map: Dict[Tuple[int, int], str],
        is_first: bool = True
    ) -> int:
        """
        Obtiene la etiqueta para un span de token
        
        Args:
            start, end: Posición del token en el texto
            entity_map: Mapa de entidades
            is_first: Si es el primer subtoken de una palabra
            
        Returns:
            Índice de la etiqueta
        """
        # Buscar entidad que contenga o intersecte con este token
        matching_entity = None
        max_overlap = 0
        
        for (ent_start, ent_end), label in entity_map.items():
            # Calcular solapamiento
            overlap_start = max(start, ent_start)
            overlap_end = min(end, ent_end)
            
            if overlap_end > overlap_start:
                overlap_len = overlap_end - overlap_start
                if overlap_len > max_overlap:
                    max_overlap = overlap_len
                    matching_entity = (label, overlap_start == ent_start)
        
        if matching_entity is None:
            return LABEL_TO_ID['O']
        
        label, is_entity_start = matching_entity
        
        if is_entity_start and is_first:
            # Es el inicio de una entidad
            return LABEL_TO_ID[label]
        elif is_entity_start:
            # Convertir B- a I- para subtokens con tinuación
            i_label = label.replace('B-', 'I-')
            return LABEL_TO_ID.get(i_label, LABEL_TO_ID['O'])
        else:
            # Continuación de entidad
            i_label = label.replace('B-', 'I-')
            return LABEL_TO_ID.get(i_label, LABEL_TO_ID['O'])
    
    def preprocess_document(
        self,
        document: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Preprocesa un documento individual
        
        Args:
            document: Documento con 'text' y 'entities'
            
        Returns:
            Diccionario procesado o None si hay error
        """
        self.stats["total_documents"] += 1
        
        text = document.get('text', '')
        entities = document.get('entities', [])
        
        if not text:
            logger.warning(f"Documento {document.get('id')} sin texto")
            return None
        
        # Validar entidades
        valid_entities, warnings = self._validate_entities(text, entities)
        if warnings:
            logger.debug(f"Documento {document.get('id')}: {len(warnings)} advertencias")
        
        # Tokenizar y alinear
        tokens, ner_tags, token_spans = self._tokenize_and_align(text, valid_entities)
        
        # Truncar si es necesario (aunque tokenizer ya lo hace)
        if len(tokens) > self.max_seq_length:
            self.stats["documents_too_long"] += 1
            tokens = tokens[:self.max_seq_length]
            ner_tags = ner_tags[:self.max_seq_length]
        
        self.stats["total_tokens"] += len(tokens)
        self.stats["total_entities"] += len([t for t in ner_tags if t > 0])
        
        return {
            "id": document.get('id', ''),
            "tokens": tokens,
            "ner_tags": ner_tags,
            "original_text": text,
            "metadata": document.get('metadata', {})
        }
    
    def process_directory(
        self,
        input_dir: str,
        pattern: str = "*.jsonl"
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Procesa todos los archivos JSONL en un directorio
        
        Args:
            input_dir: Directorio con archivos JSONL
            pattern: Patrón de archivos a procesar
            
        Returns:
            (train_data, val_data) - división 80/20
        """
        input_path = Path(input_dir)
        all_documents = []
        
        # Cargar todos los documentos
        for jsonl_file in input_path.glob(pattern):
            logger.info(f"Procesando {jsonl_file.name}")
            documents = self.load_jsonl(str(jsonl_file))
            
            for doc in documents:
                processed = self.preprocess_document(doc)
                if processed:
                    all_documents.append(processed)
        
        logger.info(f"Total de documentos procesados: {len(all_documents)}")
        
        # Dividir en train/val
        np.random.seed(42)
        indices = np.random.permutation(len(all_documents))
        split_idx = int(0.8 * len(all_documents))
        
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]
        
        train_data = [all_documents[i] for i in train_indices]
        val_data = [all_documents[i] for i in val_indices]
        
        logger.info(f"Split: {len(train_data)} train, {len(val_data)} val")
        
        return train_data, val_data
    
    def save_processed_data(
        self,
        train_data: List[Dict],
        val_data: List[Dict],
        output_dir: str
    ):
        """
        Guarda datos procesados en formato JSON
        
        Args:
            train_data: Datos de entrenamiento
            val_data: Datos de validación
            output_dir: Directorio de salida
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Guardar train
        train_file = output_path / "train.json"
        with open(train_file, 'w', encoding='utf-8') as f:
            json.dump(train_data, f, ensure_ascii=False, indent=2)
        logger.info(f"✓ Guardado: {train_file} ({len(train_data)} ejemplos)")
        
        # Guardar val
        val_file = output_path / "val.json"
        with open(val_file, 'w', encoding='utf-8') as f:
            json.dump(val_data, f, ensure_ascii=False, indent=2)
        logger.info(f"✓ Guardado: {val_file} ({len(val_data)} ejemplos)")
        
        # Guardar metadatos
        metadata = {
            "label_to_id": LABEL_TO_ID,
            "id_to_label": {str(k): v for k, v in ID_TO_LABEL.items()},
            "num_labels": len(ENTITIES),
            "ignore_index": self.ignore_index,
            "max_seq_length": self.max_seq_length,
            "statistics": self.stats
        }
        
        metadata_file = output_path / "metadata.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        logger.info(f"✓ Guardado: {metadata_file}")
    
    def print_statistics(self):
        """Imprime estadísticas del procesamiento"""
        logger.info("\n" + "="*80)
        logger.info("ESTADÍSTICAS DE PROCESAMIENTO NER")
        logger.info("="*80)
        logger.info(f"Total de documentos: {self.stats['total_documents']}")
        logger.info(f"Total de tokens: {self.stats['total_tokens']}")
        logger.info(f"Total de entidades etiquetadas: {self.stats['total_entities']}")
        logger.info(f"Documentos muy largos: {self.stats['documents_too_long']}")
        logger.info(f"Entidades solapadas (ignoradas): {self.stats['overlapping_entities']}")
        logger.info(f"Entidades no alineadas: {self.stats['unaligned_entities']}")
        logger.info(f"\nEtiquetas disponibles: {len(ENTITIES)}")
        logger.info(f"Ignore index: {self.ignore_index}")
        logger.info("="*80 + "\n")


def main():
    """Función principal"""
    import sys
    
    # Configurar logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Rutas
    current_dir = Path(__file__).parent.parent.parent
    input_dir = current_dir / "data" / "raw"
    output_dir = current_dir / "data" / "processed"
    
    logger.info(f"Directorio de entrada: {input_dir}")
    logger.info(f"Directorio de salida: {output_dir}")
    
    # Crear preprocesador
    preprocessor = NERPreprocessor(
        model_name="jinaai/jina-embeddings-v2-base-en",
        max_seq_length=512
    )
    
    # Procesar directorio
    train_data, val_data = preprocessor.process_directory(str(input_dir))
    
    # Guardar datos procesados
    preprocessor.save_processed_data(train_data, val_data, str(output_dir))
    
    # Mostrar estadísticas
    preprocessor.print_statistics()
    
    # Mostrar ejemplo
    if train_data:
        logger.info("\n" + "="*80)
        logger.info("EJEMPLO DE DOCUMENTO PROCESADO")
        logger.info("="*80)
        ejemplo = train_data[0]
        logger.info(f"ID: {ejemplo['id']}")
        logger.info(f"Número de tokens: {len(ejemplo['tokens'])}")
        logger.info(f"Número de etiquetas: {len(ejemplo['ner_tags'])}")
        logger.info(f"\nPrimeros 10 tokens:")
        for token, tag_idx in zip(ejemplo['tokens'][:10], ejemplo['ner_tags'][:10]):
            tag_name = ID_TO_LABEL.get(tag_idx, f"UNKNOWN({tag_idx})")
            logger.info(f"  {token:20} -> {tag_name}")
        logger.info("="*80)
    
    logger.info("\n✅ Procesamiento completado exitosamente")


if __name__ == "__main__":
    main()
