Sistema de Detección y Seguimiento de Personas
Sistema profesional de detección y seguimiento multi-objeto usando YOLO + DeepSORT con evaluación completa de métricas.

- Detección de personas con YOLOv8 (nano/small/medium)
- Seguimiento multi-objeto con DeepSORT (Kalman Filter + Hungarian Algorithm)
- Métricas de evaluación: mAP, MOTA, MOTP, FPS
- Soporte para video y webcam
- Visualización en tiempo real
- Exportación de resultados (video + JSON)

Estructura del Proyecto

proyecto/
├── datasets/
│   ├── MOT16/              # Dataset MOT Challenge
│   └── sample_videos/      # Videos de prueba
├── models/
│   └── weights/            # Pesos de YOLO
├── output/
│   ├── videos/             # Videos procesados
│   └── metrics/            # Métricas y reportes
├── download_datasets.py    # Descarga datasets
├── detector.py             # Detector YOLO
├── tracker.py              # Tracker DeepSORT
├── main_tracker.py         # Sistema integrado
├── evaluation.py           # Evaluación y métricas
└── README.md               # Esta documentación

Instalación

1. Clonar o crear el proyecto
bashmkdir person_tracking_system
cd person_tracking_system

2. Crear entorno virtual
bashpython -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

3. Instalar dependencias

bash# PyTorch (GPU si está disponible)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Librerías principales
pip install ultralytics opencv-python opencv-contrib-python
pip install numpy scipy filterpy scikit-learn
pip install matplotlib seaborn
pip install gdown

4. Descargar datasets y configurar
bashpython download_datasets.py

📖 Guía de Uso
Modo 1: Sistema Completo (Detección + Seguimiento)
bashpython main_tracker.py
Opciones interactivas:

Opción 1: Procesar archivo de video
Opción 2: Usar webcam en tiempo real
Opción 3: Video de ejemplo del dataset

Controles durante ejecución:

q: Salir
p: Pausar/reanudar

Modo 2: Solo Detección
bashpython detector.py

Útil para:

Probar rendimiento del detector
Ajustar umbral de confianza
Benchmarking

Modo 3: Evaluación con Ground Truth
pythonfrom evaluation import DetectionEvaluator, TrackingEvaluator

# Evaluar detección
det_eval = DetectionEvaluator(iou_threshold=0.5)
det_eval.add_frame(predictions, ground_truths)
metrics = det_eval.compute_precision_recall()
ap = det_eval.compute_ap()

# Evaluar tracking
track_eval = TrackingEvaluator()
track_eval.add_frame(predicted_tracks, gt_tracks)
mota_motp = track_eval.compute_mota_motp()

Configuración Avanzada

Ajustar Detector
En main_tracker.py o detector.py:
pythondetector = PersonDetector(
    model_name='yolov8n.pt',    # n=rápido, m=preciso, x=muy preciso
    conf_threshold=0.5,          # 0.3-0.7 recomendado
    device='auto'                # 'cpu', 'cuda', 'auto'
)
Ajustar Tracker
pythontracker = DeepSORT(
    max_age=30,          # Frames sin detección antes de eliminar
    min_hits=3,          # Detecciones para confirmar track
    iou_threshold=0.3    # Umbral IoU para asociación
)
Optimización de Rendimiento
Para mayor velocidad:

Usar yolov8n.pt (nano)
Reducir resolución del video
Aumentar conf_threshold a 0.6-0.7

Para mayor precisión:

Usar yolov8m.pt o yolov8x.pt
Reducir conf_threshold a 0.3-0.4
Reducir min_hits a 1-2

Métricas Explicadas

Detección
Precision: De todas las detecciones, ¿cuántas son correctas?
Precision = TP / (TP + FP)
Recall: De todos los objetos reales, ¿cuántos detectamos?
Recall = TP / (TP + FN)
mAP (mean Average Precision): Área bajo la curva Precision-Recall

mAP > 0.7: Excelente
mAP 0.5-0.7: Bueno
mAP < 0.5: Necesita mejora

Seguimiento
MOTA (Multiple Object Tracking Accuracy): Precisión general del tracking
MOTA = 1 - (FN + FP + IDS) / GT

MOTA > 0.5: Bueno
MOTA 0.3-0.5: Aceptable
MOTA < 0.3: Necesita mejora

MOTP (Multiple Object Tracking Precision): Precisión de localización
MOTP = IoU promedio de matches
ID Switches: Cambios incorrectos de identidad

Menos es mejor
ID Switches < 5% de GT: Excelente

Rendimiento
FPS (Frames Per Second):

FPS > 30: Tiempo real fluido
FPS 15-30: Tiempo real aceptable
FPS < 15: No tiempo real

Casos de Uso

1. Vigilancia y Seguridad
pythonsystem = PersonTrackingSystem(
    detector_model='yolov8m.pt',  # Precisión alta
    conf_threshold=0.4,
    max_age=50,  # Mantener tracks más tiempo
    min_hits=2
)

2. Análisis de Tráfico Peatonal
pythonsystem = PersonTrackingSystem(
    detector_model='yolov8n.pt',  # Velocidad alta
    conf_threshold=0.6,
    max_age=20,
    min_hits=3
)

3. Deportes y Análisis de Movimiento
pythonsystem = PersonTrackingSystem(
    detector_model='yolov8x.pt',  # Máxima precisión
    conf_threshold=0.3,
    max_age=10,  # Tracks de corta duración
    min_hits=1
)


Formatos de Datos
Detecciones
pythondetections = [
    [x1, y1, x2, y2, confidence, class_id],
    ...
]
Tracks
pythontracks = [
    [x1, y1, x2, y2, track_id],
    ...
]
Ground Truth (formato MOT)
<frame>, <id>, <x>, <y>, <width>, <height>, <conf>, <class>, <visibility>
1, 1, 100, 200, 50, 150, 1, 1, 0.8
1, 2, 300, 150, 45, 140, 1, 1, 0.9
...


Algoritmos Implementados

YOLO (You Only Look Once)
Cómo funciona:

Divide la imagen en grid
Cada celda predice bounding boxes
Usa CNN para clasificar y localizar objetos
Non-Maximum Suppression para filtrar duplicados

Ventajas:

Muy rápido (tiempo real)
Buena precisión
Una sola pasada por la red

DeepSORT (Deep Simple Online Realtime Tracking)
Componentes:

Kalman Filter: Predice posición futura

Estado: [x, y, área, ratio, vx, vy, va, vr]
Modelo de velocidad constante


Hungarian Algorithm: Asocia detecciones con tracks

Minimiza costo total de asignación
Basado en matriz de IoU


Gestión de Ciclo de Vida:

Tracks nuevos: requieren N detecciones consecutivas
Tracks confirmados: pueden perder detecciones M frames
Tracks eliminados: sin detecciones por M+ frames



Ventajas:

Robusto a oclusiones
Maneja múltiples objetos
Identidades consistentes

Solución de Problemas

Error: No se detectan personas
Causa: Umbral de confianza muy alto
Solución: Reducir conf_threshold a 0.3-0.4
Error: Demasiados falsos positivos
Causa: Umbral muy bajo
Solución: Aumentar conf_threshold a 0.6-0.7
Error: Muchos ID switches
Causa: Parámetros de tracker muy estrictos
Solución:

Reducir min_hits a 2
Aumentar iou_threshold a 0.4

Error: FPS bajo
Soluciones:

Usar modelo más pequeño (yolov8n.pt)
Reducir resolución del video
Usar GPU si está disponible

Error: CUDA out of memory
Soluciones:

Reducir resolución
Usar modelo más pequeño
Procesar por lotes más pequeños

Referencias

Papers

YOLOv8: Ultralytics - "YOLOv8: Real-time Object Detection"
DeepSORT: Wojke et al. - "Simple Online and Realtime Tracking with a Deep Association Metric"
SORT: Bewley et al. - "Simple Online and Realtime Tracking"
Kalman Filter: Kalman, R.E. - "A New Approach to Linear Filtering and Prediction Problems"

Datasets

MOT Challenge: https://motchallenge.net/
COCO Dataset: https://cocodataset.org/
CrowdHuman: https://www.crowdhuman.org/

Herramientas

Ultralytics: https://github.com/ultralytics/ultralytics
OpenCV: https://opencv.org/
FilterPy: https://github.com/rlabbe/filterpy
