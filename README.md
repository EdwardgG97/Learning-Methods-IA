# Análisis de Clustering para Estaciones de Transporte

Este proyecto implementa un modelo de Machine Learning para agrupar estaciones de transporte en categorías similares utilizando el algoritmo K-means. El objetivo es analizar patrones en la distribución y uso de las estaciones para mejorar la planificación del transporte urbano.

## Estructura del Proyecto

```
Learning-Methods-IA/
├── data/                    # Datos del proyecto
│   ├── raw/                # Datos sin procesar
│   └── processed/          # Datos procesados
├── models/                 # Modelos entrenados
├── notebooks/              # Jupyter notebooks para análisis
├── reports/                # Reportes y visualizaciones
│   └── figures/            # Gráficos generados
├── src/                    # Código fuente
│   ├── data/               # Scripts para procesamiento de datos
│   ├── features/           # Ingeniería de características
│   └── models/             # Modelos de ML
├── main.py                 # Script principal
├── requirements.txt        # Dependencias
└── README.md               # Este archivo
```

## Requisitos Previos

- Python 3.8 o superior
- pip (gestor de paquetes de Python)

## Instalación

1. **Clonar el repositorio**
   ```bash
   git clone <URL_DEL_REPOSITORIO>
   cd Learning-Methods-IA
   ```

2. **Crear y activar un entorno virtual (recomendado)**
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate
   
   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Instalar dependencias**
   ```bash
   pip install -r requirements.txt
   ```

## Uso

### Ejecución Básica

Para ejecutar el análisis con la configuración predeterminada (500 estaciones, número automático de clusters):

```bash
python main.py
```

### Opciones de Línea de Comandos

Puedes personalizar la ejecución con los siguientes parámetros:

```bash
python main.py \
    --n-estaciones 300 \      # Número de estaciones a generar (predeterminado: 500)
    --n-clusters 5 \          # Número fijo de clusters (opcional, se calcula automáticamente si no se especifica)
    --max-k 8 \              # Número máximo de clusters a probar (predeterminado: 10)
    --output-dir "data/results" \  # Directorio de salida para resultados
    --model-file "models/mi_modelo.pkl"  # Ruta para guardar el modelo
```

### Resultados

Después de la ejecución, se generarán los siguientes archivos:

- `data/processed/estaciones_raw.csv`: Datos originales generados
- `data/processed/estaciones_clusters.csv`: Resultados del clustering
- `models/transporte_kmeans.pkl`: Modelo entrenado (o la ruta especificada con --model-file)
- `reports/figures/`: Gráficos y visualizaciones

## Personalización

### Modificar las Características del Clustering

Para cambiar las características utilizadas en el clustering, edita el método `preparar_datos` en la clase `TransporteClustering` en `main.py`.

### Generar un Nuevo Conjunto de Datos

El script genera datos sintéticos automáticamente. Para usar tus propios datos:

1. Prepara un archivo CSV con las mismas columnas que `estaciones_raw.csv`
2. Modifica el script para cargar tu archivo en lugar de generar datos sintéticos

## Visualización de Resultados

Puedes encontrar las visualizaciones generadas en la carpeta `reports/figures/`:

- `clustering_result.png`: Mapa de los clusters
- `k_optimization.png`: Gráfico para determinar el número óptimo de clusters

## Contribuir

1. Haz un fork del repositorio
2. Crea una rama para tu característica (`git checkout -b feature/nueva-funcionalidad`)
3. Haz commit de tus cambios (`git commit -am 'Añadir nueva funcionalidad'`)
4. Haz push a la rama (`git push origin feature/nueva-funcionalidad`)
5. Abre un Pull Request

## Licencia

Este proyecto está bajo la Licencia MIT. Consulta el archivo [LICENSE](LICENSE) para más detalles.

---

Desarrollado para el curso de Inteligencia Artificial - Universidad Iberoamericana
