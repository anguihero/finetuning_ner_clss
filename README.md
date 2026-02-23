# 📚 Fine-tuning Jina para Clasificación de Documentos Legales

**Proyecto de Fine-tuning del modelo Jina Embeddings para tareas de clasificación y extracción de entidades en textos legales, con evaluación mediante MLflow.**

---

## 📋 Descripción

Este proyecto implementa un pipeline completo de:

1. **Fine-tuning**: Adaptación del modelo Jina para tareas específicas de documentos legales
2. **Clasificación**: Categorización automática de tipos de documentos y campos
3. **Extracción de Entidades**: NER (Named Entity Recognition) en contexto legal
4. **Evaluación**: Seguimiento de experimentos con MLflow
5. **Inferencia**: API para clasificación y extracción en tiempo real

---

## 📁 Estructura del Proyecto

```plaintext
finetunnig/
│
├── data/                          # Datos del proyecto
│   ├── raw/                       # Datos crudos originales
│   │   ├── documents.json         # Documentos legales sin procesar
│   │   └── annotations.csv        # Anotaciones manuales
│   └── processed/                 # Datos procesados
│       ├── train.jsonl            # Dataset de entrenamiento
│       ├── val.jsonl              # Dataset de validación
│       └── test.jsonl             # Dataset de prueba
│
├── src/                           # Código fuente
│   ├── modules/                   # Módulos principales
│   │   ├── classifier.py          # Clasificador de documentos
│   │   ├── entity_extractor.py    # Extractor de entidades (NER)
│   │   ├── finetuner.py           # Fine-tuning del modelo
│   │   └── evaluator.py           # Evaluación de modelos
│   ├── utils/                     # Utilidades
│   │   ├── data_loader.py         # Carga de datos
│   │   ├── preprocessing.py       # Preprocesamiento
│   │   └── metrics.py             # Métricas personalizadas
│   ├── __init__.py
│   └── config.py                  # Configuración centralizada
│
├── notebooks/                     # Jupyter notebooks
│   ├── 01_eda.ipynb               # Análisis exploratorio
│   ├── 02_finetune.ipynb          # Fine-tuning
│   └── 03_evaluation.ipynb        # Evaluación
│
├── models/                        # Modelos entrenados
│   ├── jina-finetuned/            # Modelo fine-tuned
│   └── checkpoints/               # Checkpoints durante entrenamiento
│
├── mlruns/                        # MLflow artifacts
│   └── (generado automáticamente)
│
├── docs/                          # Documentación
│   ├── SETUP.md                   # Guía de instalación
│   ├── USAGE.md                   # Guía de uso
│   └── API.md                     # Documentación de API
│
├── .env                           # Variables de entorno
├── config.yaml                    # Configuración YAML
├── train.py                       # Script de entrenamiento
├── evaluate.py                    # Script de evaluación
├── inference.py                   # Script de inferencia
├── requirements.txt               # Dependencias
├── .gitignore
└── README.md                      # Este archivo
```


---

## 🚀 Instalación

### 1. Clonar/Acceder al Proyecto

```bash
cd c:\Users\anmmu\OneDrive\Proyectos\999_Repositorios_Github\LLMs\finetunnig
```

### 2. Crear Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Instalar Dependencias

```bash
pip install -r requirements.txt
```

### 4. Configurar Variables de Entorno

```bash
cp .env.example .env
# Editar .env si es necesario
```

---

## 📊 Datos

### Estructura de Datos

Los datos deben estar en formato JSONL con la siguiente estructura:

```json
{
  "id": "doc_001",
  "text": "Ley 1525 de 2012. El artículo 1 establece...",
  "classification": {
    "tipo_ley": 1266,
    "categoria": "PROTECCIÓN DE DATOS"
  },
  "entities": [
    {
      "text": "Ley 1525 de 2012",
      "type": "LEY_NUMERO",
      "start": 0,
      "end": 16
    },
    {
      "text": "artículo 1",
      "type": "ARTICULO",
      "start": 30,
      "end": 40
    }
  ]
}
```

### Cargar Datos

```python
from src.utils.data_loader import DocumentLoader

loader = DocumentLoader()
train_data = loader.load_dataset("data/processed/train.jsonl")
```

---

## 🎯 Uso Rápido

### 1. Fine-tuning del Modelo

```bash
python train.py \
  --config config.yaml \
  --output-dir models/jina-finetuned \
  --num-epochs 10 \
  --batch-size 32
```

### 2. Evaluación

```bash
python evaluate.py \
  --model-path models/jina-finetuned \
  --test-data data/processed/test.jsonl \
  --metrics accuracy precision recall f1
```

### 3. Inferencia

```bash
python inference.py \
  --model-path models/jina-finetuned \
  --text "Ley 1525 de 2012 sobre protección de datos..."
```

---

## 🧠 Módulos Disponibles

### Classifier

```python
from src.modules.classifier import LegalDocumentClassifier

classifier = LegalDocumentClassifier(model_path="models/jina-finetuned")

result = classifier.classify("Texto del documento legal...")
# {
#   "clase": "PROTECCIÓN DE DATOS",
#   "confianza": 0.95,
#   "scores": {...}
# }
```

### Entity Extractor

```python
from src.modules.entity_extractor import LegalEntityExtractor

extractor = LegalEntityExtractor(model_path="models/jina-finetuned")

entities = extractor.extract("Ley 1525 de 2012. Artículo 5...")
# [
#   {
#     "text": "Ley 1525 de 2012",
#     "type": "LEY_NUMERO",
#     "confidence": 0.98
#   },
#   {
#     "text": "Artículo 5",
#     "type": "ARTICULO",
#     "confidence": 0.96
#   }
# ]
```

### Evaluator

```python
from src.modules.evaluator import ModelEvaluator

evaluator = ModelEvaluator(
    model_path="models/jina-finetuned",
    test_data=test_dataset
)

metrics = evaluator.evaluate()
evaluator.log_to_mlflow(metrics)
```

---

## 📈 MLflow Integration

### Ver Experimentos

```bash
mlflow ui
# Acceder a http://localhost:5000
```

### Registrar Experimento

```python
import mlflow

with mlflow.start_run(run_name="jina-finetuning-v1"):
    mlflow.log_params(config_dict)
    mlflow.log_metrics(metrics_dict)
    mlflow.log_artifact("models/jina-finetuned")
```

---

## 🔧 Configuración

### config.yaml

```yaml
model:
  base_model: "jinaai/jina-embeddings-v5-text-nano"
  fine_tune_type: "siamese"  # o "triplet"
  embedding_dim: 512

training:
  num_epochs: 10
  batch_size: 32
  learning_rate: 2e-5
  warmup_steps: 500
  
data:
  train_path: "data/processed/train.jsonl"
  val_path: "data/processed/val.jsonl"
  test_path: "data/processed/test.jsonl"
  
evaluation:
  metrics: ["accuracy", "precision", "recall", "f1", "mrr"]
  threshold: 0.5
```

---

## 📚 Documentación Adicional

- **[SETUP.md](docs/SETUP.md)** - Guía detallada de instalación
- **[USAGE.md](docs/USAGE.md)** - Guía de uso avanzado
- **[API.md](docs/API.md)** - Documentación de API

---

## 📊 Conjuntos de Datos de Ejemplo

Los datos se basan en la tabla de supervisión legal adjunta con:

**Dominios de Información:**
- TIPO DE LEY (números: 1266, 1581, etc.)
- TITULAR/QUEJOSO
- SUJETO OBLIGADO
- DATOS DE LA DENUNCIA
- TRÁMITE

**Tipos de Extracción:**
- Nombres y datos personales
- Tipo de identificación
- Dirección y contacto
- Información normativa
- Fechas y datos procedimentales

---

## ✅ Checklist de Inicio

- [ ] Clonar/acceder al proyecto
- [ ] Crear virtual environment
- [ ] Instalar dependencias (`pip install -r requirements.txt`)
- [ ] Preparar datos en `data/raw/`
- [ ] Procesar datos (`python src/utils/preprocessing.py`)
- [ ] Revisar `config.yaml`
- [ ] Ejecutar fine-tuning (`python train.py`)
- [ ] Evaluar modelo (`python evaluate.py`)
- [ ] (Opcional) Servir API (`python inference.py --serve`)

---

## 🔗 Enlaces Útiles

- [Jina Embeddings](https://jina.ai/embeddings/)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [MLflow Documentation](https://mlflow.org/)
- [Sentence Transformers](https://www.sbert.net/)

---

## 📝 Licencia

Este proyecto usa modelos open-source de Hugging Face y está licenciado bajo MIT.

---

**Última actualización:** Febrero 2026  
**Versión:** 1.0.0
