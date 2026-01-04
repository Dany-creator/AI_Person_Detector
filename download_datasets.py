"""
Script para descargar datasets públicos para detección y seguimiento
Datasets: MOT Challenge, COCO (subset personas)
"""

import os
import urllib.request
import zipfile
import gdown
from pathlib import Path

class DatasetDownloader:
    def __init__(self, root_dir='datasets'):
        """
        Inicializa el descargador de datasets
        
        Args:
            root_dir: Directorio raíz donde se guardarán los datasets
        """
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(exist_ok=True)
        
    def download_mot16(self):
        """
        Descarga el dataset MOT16 (Multiple Object Tracking Benchmark)
        Dataset estándar para evaluación de tracking
        Contiene videos con anotaciones de personas
        """
        print("📥 Descargando MOT16 dataset...")
        mot_dir = self.root_dir / 'MOT16'
        mot_dir.mkdir(exist_ok=True)
        
        # URLs del dataset MOT16
        urls = {
            'train': 'https://motchallenge.net/data/MOT16.zip',
        }
        
        try:
            # Descargar archivo ZIP
            zip_path = mot_dir / 'MOT16.zip'
            if not zip_path.exists():
                print("   Descargando archivo...")
                urllib.request.urlretrieve(urls['train'], zip_path)
            
            # Extraer archivos
            print("   Extrayendo archivos...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(mot_dir)
            
            print("✅ MOT16 descargado exitosamente")
            print(f"   Ubicación: {mot_dir}")
            
        except Exception as e:
            print(f"❌ Error descargando MOT16: {e}")
            print("   Puedes descargarlo manualmente desde: https://motchallenge.net/data/MOT16/")
    
    def download_sample_video(self):
        """
        Descarga un video de ejemplo para pruebas rápidas
        """
        print("📥 Descargando video de ejemplo...")
        video_dir = self.root_dir / 'sample_videos'
        video_dir.mkdir(exist_ok=True)
        
        # Video de ejemplo (personas caminando)
        # ID de Google Drive de un video público
        file_id = "1kGW5ZFLXdhwnXpVXdBdNi7Xvzlk7N0L5"  # Ejemplo
        output = video_dir / 'pedestrians.mp4'
        
        try:
            if not output.exists():
                # Alternativamente, puedes usar cualquier video público
                print("   ℹ️ Coloca tu propio video en:", output)
                print("   O usa la webcam con el parámetro source=0")
            else:
                print(f"✅ Video disponible en: {output}")
        except Exception as e:
            print(f"   ℹ️ Usa tu propio video o webcam")
    
    def create_directory_structure(self):
        """
        Crea la estructura de directorios del proyecto
        """
        print("📁 Creando estructura de directorios...")
        
        directories = [
            'datasets/MOT16',
            'datasets/sample_videos',
            'models/weights',
            'models/checkpoints',
            'output/detections',
            'output/tracking',
            'output/videos',
            'output/metrics',
            'logs'
        ]
        
        for dir_path in directories:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
        
        print("✅ Estructura de directorios creada")
        
    def download_yolo_weights(self):
        """
        Descarga pesos pre-entrenados de YOLO
        """
        print("📥 Descargando pesos de YOLO...")
        weights_dir = Path('models/weights')
        weights_dir.mkdir(parents=True, exist_ok=True)
        
        # Ultralytics YOLO descarga automáticamente los pesos
        # Solo creamos el directorio
        print("✅ Los pesos de YOLO se descargarán automáticamente al ejecutar")
        print(f"   Se guardarán en: {weights_dir}")
    
    def verify_datasets(self):
        """
        Verifica que los datasets estén correctamente descargados
        """
        print("\n🔍 Verificando datasets...")
        
        checks = {
            'MOT16': self.root_dir / 'MOT16',
            'Sample Videos': self.root_dir / 'sample_videos',
            'Models': Path('models/weights')
        }
        
        for name, path in checks.items():
            if path.exists():
                files = list(path.glob('*'))
                print(f"   ✅ {name}: {len(files)} archivos encontrados")
            else:
                print(f"   ⚠️ {name}: No encontrado")

def main():
    """
    Función principal para ejecutar la descarga de datasets
    """
    print("=" * 60)
    print("  DESCARGA DE DATASETS PARA DETECCIÓN Y SEGUIMIENTO")
    print("=" * 60)
    print()
    
    downloader = DatasetDownloader()
    
    # Crear estructura de directorios
    downloader.create_directory_structure()
    print()
    
    # Descargar pesos de YOLO
    downloader.download_yolo_weights()
    print()
    
    # Descargar MOT16 (opcional, es grande ~500MB)
    response = input("¿Descargar MOT16 dataset? (~500MB) [y/n]: ")
    if response.lower() == 'y':
        downloader.download_mot16()
        print()
    
    # Video de ejemplo
    downloader.download_sample_video()
    print()
    
    # Verificar
    downloader.verify_datasets()
    
    print("\n" + "=" * 60)
    print("  CONFIGURACIÓN COMPLETADA")
    print("=" * 60)
    print("\n📌 Próximos pasos:")
    print("   1. Coloca videos de prueba en: datasets/sample_videos/")
    print("   2. Ejecuta detector.py para probar detección")
    print("   3. Ejecuta tracker.py para seguimiento completo")

if __name__ == "__main__":
    main()