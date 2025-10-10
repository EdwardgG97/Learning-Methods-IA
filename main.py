"""
Script principal para el análisis de clustering de estaciones de transporte.
"""
import os
import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from geopy.distance import geodesic
from faker import Faker
import joblib

# Configuración de estilo
sns.set_theme(style="whitegrid")
sns.set_palette("husl")

class DataGenerator:
    """Clase para generar datos sintéticos de estaciones de transporte."""
    
    def __init__(self, n_estaciones=500, centro_lat=4.7109, centro_lon=-74.0721, radio_km=20):
        """
        Inicializa el generador de datos.
        
        Args:
            n_estaciones (int): Número de estaciones a generar.
            centro_lat (float): Latitud del centro del área de cobertura.
            centro_lon (float): Longitud del centro del área de cobertura.
            radio_km (float): Radio en kilómetros alrededor del centro.
        """
        self.n_estaciones = n_estaciones
        self.centro = (centro_lat, centro_lon)
        self.radio_km = radio_km
        self.fake = Faker('es_ES')
    
    def generar_estaciones(self):
        """Genera datos sintéticos de estaciones de transporte con distribución más realista."""
        lats, lons = [], []
        
        # Definir algunos puntos de interés (centro, norte, sur, este, oeste)
        puntos_interes = [
            self.centro,  # Centro
            (self.centro[0] + 0.05, self.centro[1]),  # Norte
            (self.centro[0] - 0.05, self.centro[1]),  # Sur
            (self.centro[0], self.centro[1] + 0.05),  # Este
            (self.centro[0], self.centro[1] - 0.05),  # Oeste
        ]
        
        # Distribuir las estaciones entre los puntos de interés
        for i in range(self.n_estaciones):
            # Elegir un punto de interés al azar
            punto_elegido = puntos_interes[i % len(puntos_interes)]
            
            # Generar desviación aleatoria (más concentrada cerca del punto de interés)
            desviacion = np.random.normal(0, 0.02)  # Aprox. 2km de desviación estándar
            
            # Aplicar desviación a latitud y longitud
            lat = punto_elegido[0] + desviacion * np.random.normal(0, 1)
            lon = punto_elegido[1] + desviacion * np.random.normal(0, 1)
            
            # Asegurar que no nos salgamos del radio máximo
            distancia = geodesic(self.centro, (lat, lon)).km
            if distancia > self.radio_km:
                # Si nos salimos, normalizar al radio máximo
                factor = self.radio_km / distancia
                lat = self.centro[0] + (lat - self.centro[0]) * factor
                lon = self.centro[1] + (lon - self.centro[1]) * factor
            
            lats.append(lat)
            lons.append(lon)
        
        # Crear DataFrame con los datos generados
        data = {
            'id_estacion': range(1, self.n_estaciones + 1),
            'nombre_estacion': [f"Estación {self.fake.street_name()}" for _ in range(self.n_estaciones)],
            'latitud': lats,
            'longitud': lons,
            'pasajeros_diarios': np.random.poisson(5000, self.n_estaciones).clip(1000, 15000),
            'conexiones': np.random.poisson(3, self.n_estaciones).clip(1, 10),
            'tipo_zona': np.random.choice(['residencial', 'comercial', 'mixta'], self.n_estaciones, p=[0.4, 0.3, 0.3]),
            'tiene_estacionamiento': np.random.choice([True, False], self.n_estaciones, p=[0.3, 0.7])
        }
        
        df = pd.DataFrame(data)
        
        # Calcular distancia al centro
        df['distancia_centro_km'] = df.apply(
            lambda row: geodesic(self.centro, (row['latitud'], row['longitud'])).km,
            axis=1
        )
        
        return df

class TransporteClustering:
    """Clase para realizar clustering de estaciones de transporte."""
    
    def __init__(self, n_clusters=None, random_state=42):
        """
        Inicializa el modelo de clustering.
        
        Args:
            n_clusters (int, optional): Número de clusters. Si es None, se determina automáticamente.
            random_state (int): Semilla para reproducibilidad.
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.features = None
        
    def preparar_datos(self, df):
        """
        Prepara los datos para el clustering.
        
        Args:
            df (pd.DataFrame): DataFrame con los datos de las estaciones.
            
        Returns:
            np.array: Datos preparados para el clustering.
        """
        # Codificación de variables categóricas
        df_encoded = pd.get_dummies(df, columns=['tipo_zona', 'tiene_estacionamiento'])
        
        # Selección de características
        self.features = [
            'latitud', 'longitud', 'pasajeros_diarios', 'conexiones',
            'distancia_centro_km', 'tipo_zona_comercial', 'tipo_zona_mixta',
            'tipo_zona_residencial', 'tiene_estacionamiento_False',
            'tiene_estacionamiento_True'
        ]
        
        # Asegurarse de que todas las columnas necesarias estén presentes
        for col in self.features:
            if col not in df_encoded.columns:
                df_encoded[col] = 0
        
        X = df_encoded[self.features]
        
        # Estandarización
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled
    
    def encontrar_k_optimo(self, X, max_k=10):
        """
        Encuentra el número óptimo de clusters usando el método del codo y la silueta.
        
        Args:
            X (np.array): Datos para clustering.
            max_k (int): Número máximo de clusters a probar.
            
        Returns:
            int: Número óptimo de clusters.
        """
        inercia = []
        silhouette_scores = []
        k_values = range(2, max_k + 1)
        
        for k in k_values:
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            kmeans.fit(X)
            inercia.append(kmeans.inertia_)
            
            # Calcular puntuación de silueta
            if len(X) > k:  # Necesitamos al menos 2 muestras por cluster
                score = silhouette_score(X, kmeans.labels_)
                silhouette_scores.append(score)
            else:
                silhouette_scores.append(0)
        
        # Método del codo
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(k_values, inercia, 'bo-')
        plt.xlabel('Número de Clusters (k)')
        plt.ylabel('Inercia')
        plt.title('Método del Codo')
        
        # Método de la silueta
        plt.subplot(1, 2, 2)
        plt.plot(k_values, silhouette_scores, 'ro-')
        plt.xlabel('Número de Clusters (k)')
        plt.ylabel('Puntuación de Silueta')
        plt.title('Método de la Silueta')
        
        plt.tight_layout()
        
        # Guardar gráfico
        os.makedirs('reports/figures', exist_ok=True)
        plt.savefig('reports/figures/k_optimization.png')
        plt.close()
        
        # Encontrar el k óptimo (máxima silueta)
        k_optimo = k_values[np.argmax(silhouette_scores)]
        print(f"Número óptimo de clusters (según silueta): {k_optimo}")
        
        return k_optimo
    
    def entrenar(self, X, n_clusters=None):
        """
        Entrena el modelo de clustering.
        
        Args:
            X (np.array): Datos para entrenamiento.
            n_clusters (int, optional): Número de clusters. Si es None, se determina automáticamente.
            
        Returns:
            np.array: Etiquetas de los clusters.
        """
        if n_clusters is None and self.n_clusters is None:
            n_clusters = self.encontrar_k_optimo(X)
        elif self.n_clusters is not None:
            n_clusters = self.n_clusters
            
        self.model = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
        etiquetas = self.model.fit_predict(X)
        
        return etiquetas
    
    def evaluar(self, X, etiquetas):
        """
        Evalúa el modelo de clustering.
        
        Args:
            X (np.array): Datos utilizados para el clustering.
            etiquetas (np.array): Etiquetas de los clusters.
            
        Returns:
            dict: Métricas de evaluación.
        """
        if len(np.unique(etiquetas)) < 2:
            return {
                'silhouette': None,
                'calinski_harabasz': None,
                'davies_bouldin': None
            }
        
        metrics = {
            'silhouette': silhouette_score(X, etiquetas),
            'calinski_harabasz': calinski_harabasz_score(X, etiquetas),
            'davies_bouldin': davies_bouldin_score(X, etiquetas)
        }
        
        return metrics
    
    def visualizar_clusters(self, df, etiquetas, output_file=None):
        """
        Visualiza los resultados del clustering.
        
        Args:
            df (pd.DataFrame): DataFrame con los datos originales.
            etiquetas (np.array): Etiquetas de los clusters.
            output_file (str, optional): Ruta para guardar la visualización.
        """
        plt.figure(figsize=(14, 10))
        
        # Calcular tamaños normalizados (escala 10-210)
        min_pasajeros = df['pasajeros_diarios'].min()
        max_pasajeros = df['pasajeros_diarios'].max()
        sizes = 10 + 200 * (df['pasajeros_diarios'] - min_pasajeros) / (max_pasajeros - min_pasajeros)
        
        # Gráfico de dispersión 2D
        scatter = plt.scatter(
            df['longitud'], 
            df['latitud'], 
            c=etiquetas, 
            cmap='viridis',
            s=sizes,  # Tamaño normalizado según número de pasajeros
            alpha=0.7
        )
        
        # Configuración del gráfico
        plt.title('Clustering de Estaciones de Transporte', fontsize=16)
        plt.xlabel('Longitud', fontsize=12)
        plt.ylabel('Latitud', fontsize=12)
        
        # Leyenda para los tamaños (mostrando valores reales)
        legend_sizes = [df['pasajeros_diarios'].min(), 
                       df['pasajeros_diarios'].median(), 
                       df['pasajeros_diarios'].max()]
        
        for size in legend_sizes:
            plt.scatter([], [], c='gray', alpha=0.6, 
                      s=10 + 200 * (size - min_pasajeros) / (max_pasajeros - min_pasajeros),
                      label=f'{int(size):,} pasajeros'.replace(',', '.'))
        
        plt.legend(scatterpoints=1, frameon=True, labelspacing=1.5, title='Número de Pasajeros')
        plt.colorbar(label='Cluster')
        plt.grid(True, alpha=0.3)
        
        if output_file:
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def guardar_modelo(self, filepath):
        """
        Guarda el modelo entrenado.
        
        Args:
            filepath (str): Ruta para guardar el modelo.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'features': self.features
        }, filepath)
        print(f"Modelo guardado en {filepath}")
    
    @classmethod
    def cargar_modelo(cls, filepath):
        """
        Carga un modelo guardado.
        
        Args:
            filepath (str): Ruta del modelo guardado.
            
        Returns:
            TransporteClustering: Instancia con el modelo cargado.
        """
        data = joblib.load(filepath)
        instance = cls()
        instance.model = data['model']
        instance.scaler = data['scaler']
        instance.features = data['features']
        return instance

def main():
    """Función principal que orquesta el flujo de trabajo."""
    # Configuración de argumentos de línea de comandos
    parser = argparse.ArgumentParser(description='Clustering de estaciones de transporte con K-means')
    parser.add_argument('--n-estaciones', type=int, default=500,
                      help='Número de estaciones a generar')
    parser.add_argument('--n-clusters', type=int, default=None,
                      help='Número de clusters (si no se especifica, se determina automáticamente)')
    parser.add_argument('--max-k', type=int, default=10,
                      help='Número máximo de clusters a probar (solo si no se especifica n-clusters)')
    parser.add_argument('--output-dir', type=str, default='data/processed',
                      help='Directorio para guardar los resultados')
    parser.add_argument('--model-file', type=str, default='models/transporte_kmeans.pkl',
                      help='Ruta para guardar el modelo entrenado')
    
    args = parser.parse_args()
    
    print("="*50)
    print("INICIO DEL PROCESO DE CLUSTERING")
    print("="*50)
    
    # 1. Generar datos sintéticos
    print("\n[1/4] Generando datos sintéticos...")
    generador = DataGenerator(n_estaciones=args.n_estaciones)
    df_estaciones = generador.generar_estaciones()
    
    # Crear directorio de salida si no existe
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Guardar datos crudos
    raw_file = os.path.join(args.output_dir, 'estaciones_raw.csv')
    df_estaciones.to_csv(raw_file, index=False)
    print(f"  - Datos crudos guardados en {raw_file}")
    
    # 2. Preparar datos para el modelo
    print("\n[2/4] Preparando datos para el modelo...")
    clustering = TransporteClustering(n_clusters=args.n_clusters)
    X = clustering.preparar_datos(df_estaciones)
    
    # 3. Entrenar modelo
    print("\n[3/4] Entrenando modelo de clustering...")
    etiquetas = clustering.entrenar(X)
    
    # 4. Evaluar modelo
    print("\n[4/4] Evaluando modelo...")
    metricas = clustering.evaluar(X, etiquetas)
    print("\nMétricas de evaluación:")
    for nombre, valor in metricas.items():
        print(f"  - {nombre}: {valor:.4f}" if valor is not None else f"  - {nombre}: N/A")
    
    # 5. Guardar resultados
    print("\nGuardando resultados...")
    # Guardar modelo
    clustering.guardar_modelo(args.model_file)
    
    # Guardar resultados del clustering
    df_resultados = df_estaciones.copy()
    df_resultados['cluster'] = etiquetas
    resultados_file = os.path.join(args.output_dir, 'estaciones_clusters.csv')
    df_resultados.to_csv(resultados_file, index=False)
    print(f"  - Resultados del clustering guardados en {resultados_file}")
    
    # 6. Visualizar clusters
    print("\nGenerando visualizaciones...")
    plot_file = 'reports/figures/clustering_result.png'
    clustering.visualizar_clusters(df_estaciones, etiquetas, output_file=plot_file)
    print(f"  - Visualización guardada en {plot_file}")
    
    # 7. Mostrar resumen de clusters
    print("\nResumen de clusters:")
    resumen = df_resultados.groupby('cluster').agg({
        'pasajeros_diarios': ['mean', 'count'],
        'conexiones': 'mean',
        'distancia_centro_km': 'mean'
    }).round(2)
    print(resumen)
    
    print("\n" + "="*50)
    print("PROCESO COMPLETADO EXITOSAMENTE")
    print("="*50)

if __name__ == "__main__":
    main()
