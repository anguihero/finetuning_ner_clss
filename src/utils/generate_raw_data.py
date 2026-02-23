"""
Generador de dataset sintético para entrenamient o NER en contexto legal colombiano.

Este script genera 30 ejemplos realistas de quejas formales dirigidas a la 
Superintendencia de Industria y Comercio (SIC) basadas en plantillas jurídicas.

Requiere: pip install faker
Uso: python src/utils/generate_raw_data.py
"""

import json
import random
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Any
import logging

# Intenta importar faker, si no está disponible, proporciona alternativa
try:
    from faker import Faker
    HAS_FAKER = True
except ImportError:
    HAS_FAKER = False
    print("⚠️  Faker no está instalado. Instalando con: pip install faker")
    print("Por ahora se usarán datos generados manualmente.")

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LegalComplaintGenerator:
    """Generador de quejas legales realistas para SIC"""
    
    def __init__(self, locale: str = 'es_CO', random_seed: int = 42):
        """
        Inicializa el generador
        
        Args:
            locale: Localización para Faker (es_CO para Colombia)
            random_seed: Seed para reproducibilidad
        """
        random.seed(random_seed)
        if HAS_FAKER:
            self.fake = Faker(locale)
            Faker.seed(random_seed)
        else:
            self.fake = None
        
        # Datos colombianos para generar variabilidad
        self.nombres_cortos = [
            "Ana Paz", "Luis Díaz", "José María", "Elena López",
            "Carlos Ruiz", "Patricia Gómez", "Fernando Vega", "Marta Silva"
        ]
        
        self.nombres_largos = [
            "María de los Ángeles Rodríguez-Santander",
            "Juan Francisco López-García de la Rosa",
            "Ana Catalina Martínez-Rodríguez Osorio",
            "Carlos Santiago Pérez-Gómez Fernández",
            "Patricia Eugenia Ramírez-Vega Montoya",
            "Diego Leonardo Quintero-Salazar Londoño",
            "Adriana Marcela Córdoba-Castillo Moreno",
            "Roberto Augusto Hernández-Vargas Acosta"
        ]
        
        self.ciudades_colombia = [
            ("Bogotá", "Cundinamarca"),
            ("Medellín", "Antioquia"),
            ("Cali", "Valle del Cauca"),
            ("Barranquilla", "Atlántico"),
            ("Cartagena", "Bolívar"),
            ("Bucaramanga", "Santander"),
            ("Cúcuta", "Norte de Santander"),
            ("Santa Marta", "Magdalena"),
            ("Pereira", "Risaralda"),
            ("Manizales", "Caldas"),
            ("Armenia", "Quindío"),
            ("Pasto", "Nariño"),
            ("Popayán", "Cauca"),
            ("Quibdó", "Chocó"),
            ("Ibagué", "Tolima"),
            ("Villavicencio", "Meta"),
            ("Yopal", "Casanare"),
            ("Tunja", "Boyacá"),
            ("Valledupar", "Cesar"),
            ("Montería", "Córdoba")
        ]
        
        self.tipos_documento = ["CC", "CE", "NIT", "Pasaporte"]
        
        self.sujetos_obligados = [
            {"nombre": "Banco de Bogotá S.A.", "tipo_id": "NIT", "num_id": "860001022-1"},
            {"nombre": "Walmart de Colombia S.A.", "tipo_id": "NIT", "num_id": "860005260-9"},
            {"nombre": "Telefónica Moviles Colombia", "tipo_id": "NIT", "num_id": "800192272-0"},
            {"nombre": "Avianca S.A.", "tipo_id": "NIT", "num_id": "800045248-5"},
            {"nombre": "Grupo Éxito S.A.", "tipo_id": "NIT", "num_id": "890302462-1"},
            {"nombre": "Comfama", "tipo_id": "NIT", "num_id": "890903402-2"},
            {"nombre": "EPS SaludCoop", "tipo_id": "NIT", "num_id": "860007455-0"},
            {"nombre": "Claro Colombia", "tipo_id": "NIT", "num_id": "860001022-8"},
            {"nombre": "Rappi Colombia", "tipo_id": "NIT", "num_id": "901413148-3"},
            {"nombre": "Netflix Colombia", "tipo_id": "NIT", "num_id": "901160408-8"},
        ]
    
    def generar_fecha(self, formato: str = None) -> Tuple[str, str]:
        """
        Genera fecha en formato variado
        
        Args:
            formato: Tipo de formato ('largo', 'iso', 'corto')
            
        Returns:
            Tupla con (fecha_formateada, fecha_normalizada)
        """
        if formato is None:
            formato = random.choice(['largo', 'iso', 'corto'])
        
        fecha = datetime.now() - timedelta(days=random.randint(30, 365))
        
        if formato == 'largo':
            meses = {
                1: "enero", 2: "febrero", 3: "marzo", 4: "abril",
                5: "mayo", 6: "junio", 7: "julio", 8: "agosto",
                9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre"
            }
            fecha_str = f"{fecha.day} de {meses[fecha.month]} de {fecha.year}"
        elif formato == 'iso':
            fecha_str = fecha.strftime('%Y-%m-%d')
        else:  # corto
            fecha_str = fecha.strftime('%d/%m/%y')
        
        return fecha_str, fecha.isoformat()
    
    def generar_numero_documento(self, tipo: str) -> str:
        """
        Genera número de documento variado
        
        Args:
            tipo: Tipo de documento (CC, CE, NIT, Pasaporte)
            
        Returns:
            Número de documento formateado
        """
        if tipo == "CC":
            return f"{random.randint(1000000, 99999999)}"
        elif tipo == "CE":
            return f"CE{random.randint(100000, 999999)}"
        elif tipo == "NIT":
            base = random.randint(100000000, 999999999)
            digito = random.randint(0, 9)
            return f"{base}-{digito}"
        elif tipo == "Pasaporte":
            return f"P{random.randint(100000000, 999999999)}"
        else:
            return f"{random.randint(1000000, 99999999)}"
    
    def generar_email(self, nombre: str) -> str:
        """
        Genera email realista basado en nombre
        
        Args:
            nombre: Nombre de la persona
            
        Returns:
            Email formateado
        """
        partes = nombre.lower().split()
        username = f"{partes[0]}.{partes[-1]}".replace("á", "a").replace("é", "e").replace("í", "i").replace("ó", "o").replace("ú", "u")
        dominios = ["gmail.com", "hotmail.com", "outlook.com", "yahoo.es", "email.colombiano.co"]
        return f"{username}{random.randint(1, 99)}@{random.choice(dominios)}"
    
    def generar_direccion(self, ciudad: str = None) -> str:
        """
        Genera dirección realista
        
        Args:
            ciudad: Ciudad (opcional)
            
        Returns:
            Dirección formateada
        """
        numero_calle = random.randint(1, 200)
        numero_edificio = random.randint(1, 50)
        apto = random.randint(101, 1203)
        frases = [
            f"Calle {numero_calle} No. {numero_edificio}-{apto}",
            f"Avenida {numero_calle} No. {numero_edificio} Apartamento {apto}",
            f"Carrera {numero_calle} No. {numero_edificio}-{apto}",
            f"Diagonal {numero_calle} No. {numero_edificio} Casa {apto}",
        ]
        direccion = random.choice(frases)
        
        if ciudad:
            barrios = ["Centro", "San Alonso", "Laureles", "Envigado", "Sabaneta", "Itagüí"]
            direccion += f", {random.choice(barrios)}, {ciudad}"
        
        return direccion
    
    def generar_queja_legal(self, numero: int) -> Dict[str, Any]:
        """
        Genera una queja legal completa con entidades etiquetadas
        
        Args:
            numero: Número de queja para ID
            
        Returns:
            Diccionario con texto y entidades etiquetadas
        """
        # Seleccionar variantes aleatorias
        es_nombre_largo = random.choice([True, False])
        titular_nombre = random.choice(self.nombres_largos if es_nombre_largo else self.nombres_cortos)
        
        tipo_doc = random.choice(self.tipos_documento)
        num_doc = self.generar_numero_documento(tipo_doc)
        
        ciudad, region = random.choice(self.ciudades_colombia)
        email = self.generar_email(titular_nombre)
        direccion = self.generar_direccion(ciudad)
        
        fecha_reclamo, fecha_norm_reclamo = self.generar_fecha()
        fecha_queja, fecha_norm_queja = self.generar_fecha()
        
        sujeto_obligado = random.choice(self.sujetos_obligados)
        
        # Construir el texto de la queja
        plantilla = self._construir_plantilla_queja(
            titular_nombre=titular_nombre,
            tipo_doc=tipo_doc,
            num_doc=num_doc,
            direccion=direccion,
            email=email,
            ciudad=ciudad,
            region=region,
            fecha_reclamo=fecha_reclamo,
            fecha_queja=fecha_queja,
            sujeto_nom=sujeto_obligado["nombre"],
            sujeto_tipo_id=sujeto_obligado["tipo_id"],
            sujeto_num_id=sujeto_obligado["num_id"]
        )
        
        # Ahora tenemos el texto completo, necesitamos encontrar las posiciones de las entidades
        entidades = self._extraer_entidades_con_offsets(
            texto=plantilla,
            titular_nombre=titular_nombre,
            tipo_doc=tipo_doc,
            num_doc=num_doc,
            direccion=direccion,
            email=email,
            ciudad=ciudad,
            region=region,
            fecha_reclamo=fecha_reclamo,
            fecha_queja=fecha_queja,
            sujeto_nom=sujeto_obligado["nombre"],
            sujeto_tipo_id=sujeto_obligado["tipo_id"],
            sujeto_num_id=sujeto_obligado["num_id"]
        )
        
        return {
            "id": f"QUEJA_SIC_{numero:03d}",
            "text": plantilla,
            "entities": entidades,
            "metadata": {
                "titular": titular_nombre,
                "sujeto_obligado": sujeto_obligado["nombre"],
                "ciudad": ciudad,
                "region": region
            }
        }
    
    def _construir_plantilla_queja(
        self,
        titular_nombre: str,
        tipo_doc: str,
        num_doc: str,
        direccion: str,
        email: str,
        ciudad: str,
        region: str,
        fecha_reclamo: str,
        fecha_queja: str,
        sujeto_nom: str,
        sujeto_tipo_id: str,
        sujeto_num_id: str
    ) -> str:
        """Construye el texto completo de una queja legal"""
        
        hechos_demandados = [
            "incumplimiento de obligaciones contractuales derivadas del contrato de servicios celebrado",
            "cobro indebido de valores no autorizados en la cuenta del demandante",
            "prestación de servicios deficiente y contraria a los estándares de calidad pactados",
            "negativa injustificada de la empresa a procesar solicitud de cancelación de contrato",
            "violación de derechos al debido proceso en la tramitación de reclamos previos",
            "discriminación y trato desigual comparado con otros clientes en idéntica situación",
            "daño moral derivado de la mala prestación del servicio y falta de respuesta oportuna",
            "publicación indebida de información personal en sistemas de cartera morosa sin justificación"
        ]
        
        pretensiones = [
            "se ordene al demandado la inmediata restitución de los valores cobrados indebidamente",
            "se declare nula la obligación que pretende cobrar el demandado",
            "se condene al demandado al pago de perjuicios morales por incumplimiento",
            "se ordene la inmediata cancelación de los registros en sistemas de cartera",
            "se impose una amonestación pública al demandado por violación de derechos del consumidor"
        ]
        
        texto = f"""QUEJA FORMAL PRESENTADA ANTE LA SUPERINTENDENCIA DE INDUSTRIA Y COMERCIO

IDENTIFICACIÓN DE QUIEN PRESENTA LA QUEJA:

Nombre: {titular_nombre}
Tipo de Identificación: {tipo_doc}
Número de Identificación: {num_doc}
Dirección: {direccion}
Email: {email}
Región: {region}
Ciudad: {ciudad}

---

DATOS DEL RECLAMO:

Fecha de radicación del reclamo previo ante el sujeto obligado: {fecha_reclamo}
Fecha de presentación de esta queja ante la SIC: {fecha_queja}

---

IDENTIFICACIÓN DEL SUJETO OBLIGADO DEMANDADO:

Nombre: {sujeto_nom}
Tipo de Identificación: {sujeto_tipo_id}
Número de Identificación: {sujeto_num_id}

---

HECHOS QUE FUNDAMENTAN LA QUEJA:

En primer término, expongo los hechos relevantes que dan origen a la presente queja: {random.choice(hechos_demandados)}. 

Estos hechos ocurrieron de manera flagrante, incumpliendo el deber de diligencia que todo prestador de servicios debe observar hacia los consumidores. La empresa {sujeto_nom} incurrió en conducta discriminatoria y abusiva, aprovechándose de su posición dominante en el mercado para imponer condiciones que vulneran los derechos fundamentales de los consumidores.

Adicionalmente, debo señalar que previamente presenté reclamo formal ante {sujeto_nom} en fecha {fecha_reclamo}, el cual fue desatendido de manera injustificada y contraria a los términos legales establecidos en el Código de Comercio y la normatividad sobre protección de derechos de los consumidores.

---

FUNDAMENTOS DE DERECHO:

La presente queja se fundamenta en las disposiciones contenidas en la Ley 1480 de 2011 Estatuto del Consumidor, que consagra derechos fundamentales de los consumidores tales como: el derecho a la información clara y veraz, el derecho a la protección de intereses legítimos, y el derecho a una solución efectiva de controversias.

Así mismo, se invocan las normas contenidas en el Código de Comercio, especialmente aquellas relativas a la terminación de contratos y la terminación de servicios, las cuales otorgan facultades expresas al consumidor para dar por terminada cualquier relación contractual.

La Superintendencia de Industria y Comercio, por mandato legal, está investida de competencia para conocer de este tipo de quejas y para ejercer vigilancia sobre el cumplimiento por parte de los empresarios de sus obligaciones frente a los consumidores.

---

PETITORIO:

En atención a lo anterior, respetuosamente solicito a este despacho que se sirva:

1. {random.choice(pretensiones)}
2. Se investigue a fondo la conducta de {sujeto_nom} por violación de derechos del consumidor
3. Se ordene al demandado abstenerse de futuras prácticas discriminatorias
4. Se imponga la sanción pecuniaria que conforme a la ley corresponda

Lo anterior, en salvaguarda de los derechos fundamentales consagrados en la Constitución Política Colombiana y en las normas infraconstitucionales de protección al consumidor.

Atentamente,

{titular_nombre}
{tipo_doc} {num_doc}
"""
        return texto
    
    def _extraer_entidades_con_offsets(
        self,
        texto: str,
        titular_nombre: str,
        tipo_doc: str,
        num_doc: str,
        direccion: str,
        email: str,
        ciudad: str,
        region: str,
        fecha_reclamo: str,
        fecha_queja: str,
        sujeto_nom: str,
        sujeto_tipo_id: str,
        sujeto_num_id: str
    ) -> List[Dict[str, Any]]:
        """
        Extrae entidades del texto con sus offsets (start, end)
        
        Returns:
            Lista de entidades con formato BIO
        """
        entidades = []
        contador = 0
        
        # Tuplas de (texto_a_buscar, label_prefix, skip_next)
        items_a_buscar = [
            (titular_nombre, "B-TITULAR_NOMBRE", False),
            (tipo_doc, "B-TITULAR_TIPO_ID", False),
            (num_doc, "B-TITULAR_NUM_ID", False),
            (direccion, "B-TITULAR_DIRECCION", False),
            (email, "B-TITULAR_EMAIL", False),
            (region, "B-TITULAR_REGION", False),
            (ciudad, "B-TITULAR_CIUDAD", False),
            (fecha_reclamo, "B-TRAMITE_FECHA_RECLAMO_PREVIO", False),
            (fecha_queja, "B-TRAMITE_FECHA_QUEJA_SIC", False),
            (sujeto_nom, "B-SUJETO_OBLIGADO_NOMBRE", False),
            (sujeto_tipo_id, "B-SUJETO_OBLIGADO_TIPO_ID", False),
            (sujeto_num_id, "B-SUJETO_OBLIGADO_NUM_ID", False),
        ]
        
        # Buscar cada entidad en el texto
        for item_texto, label, _ in items_a_buscar:
            # Buscar todas las ocurrencias del item en el texto
            start = 0
            ocurrencias = 0
            while True:
                pos = texto.find(item_texto, start)
                if pos == -1:
                    break
                
                # Solo incluir las primeras 3 ocurrencias de cada entidad
                if ocurrencias < 3:
                    entidades.append({
                        "start": pos,
                        "end": pos + len(item_texto),
                        "label": label,
                        "text": item_texto
                    })
                    ocurrencias += 1
                
                start = pos + 1
        
        # Ordenar por posición de inicio
        entidades.sort(key=lambda x: x['start'])
        
        return entidades
    
    def generar_dataset(self, num_ejemplos: int = 30) -> List[Dict[str, Any]]:
        """
        Genera dataset completo de quejas
        
        Args:
            num_ejemplos: Número de ejemplos a generar
            
        Returns:
            Lista de quejas con entidades
        """
        logger.info(f"Generando {num_ejemplos} ejemplos de quejas legales...")
        
        dataset = []
        for i in range(1, num_ejemplos + 1):
            queja = self.generar_queja_legal(i)
            dataset.append(queja)
            
            if i % 5 == 0:
                logger.info(f"✓ Generados {i}/{num_ejemplos} ejemplos")
        
        logger.info(f"✓ Dataset completamente generado: {num_ejemplos} ejemplos")
        return dataset
    
    def guardar_jsonl(self, dataset: List[Dict], output_path: str):
        """
        Guarda dataset en formato JSONL
        
        Args:
            dataset: Lista de exemplos
            output_path: Ruta de salida
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for ejemplo in dataset:
                f.write(json.dumps(ejemplo, ensure_ascii=False) + '\n')
        
        logger.info(f"✓ Dataset guardado en: {output_file}")
        logger.info(f"  Total de ejemplos: {len(dataset)}")
        logger.info(f"  Tamaño del archivo: {output_file.stat().st_size / 1024:.2f} KB")


def main():
    """Función principal"""
    
    # Obtener rutas
    current_dir = Path(__file__).parent.parent.parent
    output_dir = current_dir / "data" / "raw"
    output_file = output_dir / "legal_complaints.jsonl"
    
    logger.info(f"Directorio de trabajo: {current_dir}")
    logger.info(f"Archivo de salida: {output_file}")
    
    # Crear generador
    generador = LegalComplaintGenerator(locale='es_CO', random_seed=42)
    
    # Generar dataset
    dataset = generador.generar_dataset(num_ejemplos=30)
    
    # Guardar en JSONL
    generador.guardar_jsonl(dataset, str(output_file))
    
    # Mostrar estadísticas
    logger.info("\n" + "="*80)
    logger.info("ESTADÍSTICAS DEL DATASET GENERADO")
    logger.info("="*80)
    
    total_entidades = sum(len(queja['entities']) for queja in dataset)
    promedio_entidades = total_entidades / len(dataset)
    total_chars = sum(len(queja['text']) for queja in dataset)
    promedio_chars = total_chars / len(dataset)
    
    logger.info(f"Total de ejemplos: {len(dataset)}")
    logger.info(f"Total de entidades: {total_entidades}")
    logger.info(f"Promedio de entidades por ejemplo: {promedio_entidades:.1f}")
    logger.info(f"Total de caracteres: {total_chars:,}")
    logger.info(f"Promedio de caracteres por ejemplo: {promedio_chars:.0f}")
    
    # Mostrar tipos de entidades
    tipos_entidades = set()
    for queja in dataset:
        for ent in queja['entities']:
            tipos_entidades.add(ent['label'])
    
    logger.info(f"\nTipos de entidades encontradas ({len(tipos_entidades)}):")
    for tipo in sorted(tipos_entidades):
        logger.info(f"  - {tipo}")
    
    # Mostrar ejemplo
    logger.info("\n" + "="*80)
    logger.info("EJEMPLO DE QUEJA GENERADA")
    logger.info("="*80)
    ejemplo = dataset[0]
    logger.info(f"ID: {ejemplo['id']}")
    logger.info(f"Titular: {ejemplo['metadata']['titular']}")
    logger.info(f"Sujeto obligado: {ejemplo['metadata']['sujeto_obligado']}")
    logger.info(f"Número de entidades: {len(ejemplo['entities'])}")
    logger.info(f"\nPrimeras 500 caracteres del texto:")
    logger.info(ejemplo['text'][:500] + "...\n")
    
    logger.info("✅ Generación completada exitosamente")
    
    return dataset


if __name__ == "__main__":
    dataset = main()
