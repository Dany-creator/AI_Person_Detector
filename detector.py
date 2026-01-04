"""
Detector de Personas usando YOLO
Implementación completa con optimizaciones y métricas
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from pathlib import Path
import time
from collections import defaultdict

class PersonDetector:
    def __init__(self, model_name='yolov8n.pt', conf_threshold=0.5, device='auto'):
        """
        Inicializa el detector de personas
        
        Args:
            model_name: Nombre del modelo YOLO ('yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt')
                       n=nano (rápido), s=small, m=medium (más preciso)
            conf_threshold: Umbral de confianza para detecciones (0-1)
            device: 'auto', 'cpu', o 'cuda' para GPU
        """
        print(f"🔧 Inicializando detector YOLO: {model_name}")
        
        # Configurar dispositivo (CPU o GPU)
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"   Dispositivo: {self.device.upper()}")
        
        # Cargar modelo YOLO
        self.model = YOLO(model_name)
        self.model.to(self.device)
        
        # Parámetros de detección
        self.conf_threshold = conf_threshold
        self.person_class_id = 0  # ID de clase "person" en COCO
        
        # Métricas
        self.metrics = {
            'total_frames': 0,
            'total_detections': 0,
            'fps_history': [],
            'inference_times': []
        }
        
        print(f"✅ Detector inicializado (confianza mínima: {conf_threshold})")
    
    def detect_persons(self, frame):
        """
        Detecta personas en un frame
        
        Args:
            frame: Imagen BGR de OpenCV
            
        Returns:
            detections: Lista de detecciones [x1, y1, x2, y2, confidence, class_id]
        """
        start_time = time.time()
        
        # Realizar inferencia
        results = self.model(frame, verbose=False)[0]
        
        # Filtrar solo personas (class_id = 0)
        detections = []
        for box in results.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            
            # Solo personas con confianza suficiente
            if class_id == self.person_class_id and confidence >= self.conf_threshold:
                # Obtener coordenadas del bounding box
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                detections.append([x1, y1, x2, y2, confidence, class_id])
        
        # Actualizar métricas
        inference_time = time.time() - start_time
        self.metrics['inference_times'].append(inference_time)
        self.metrics['total_frames'] += 1
        self.metrics['total_detections'] += len(detections)
        
        return np.array(detections) if detections else np.empty((0, 6))
    
    def draw_detections(self, frame, detections, color=(0, 255, 0)):
        """
        Dibuja las detecciones en el frame
        
        Args:
            frame: Imagen BGR
            detections: Array de detecciones
            color: Color del bounding box (B, G, R)
            
        Returns:
            frame: Imagen con detecciones dibujadas
        """
        frame_with_boxes = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2, conf, class_id = det
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Dibujar bounding box
            cv2.rectangle(frame_with_boxes, (x1, y1), (x2, y2), color, 2)
            
            # Etiqueta con confianza
            label = f'Person {conf:.2f}'
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            
            # Fondo para el texto
            cv2.rectangle(frame_with_boxes, 
                         (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1),
                         color, -1)
            
            # Texto
            cv2.putText(frame_with_boxes, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return frame_with_boxes
    
    def process_video(self, video_path, output_path=None, display=True):
        """
        Procesa un video completo detectando personas
        
        Args:
            video_path: Ruta al video de entrada (o 0 para webcam)
            output_path: Ruta para guardar video de salida (opcional)
            display: Mostrar video en tiempo real
            
        Returns:
            metrics: Diccionario con métricas de rendimiento
        """
        print(f"\n📹 Procesando video: {video_path}")
        
        # Abrir video
        cap = cv2.VideoCapture(video_path if video_path != 'webcam' else 0)
        
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {video_path}")
        
        # Propiedades del video
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"   Resolución: {width}x{height}")
        print(f"   FPS: {fps}")
        print(f"   Total frames: {total_frames}")
        
        # Configurar escritor de video
        writer = None
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
            print(f"   Guardando en: {output_path}")
        
        # Procesar frames
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Detectar personas
                detections = self.detect_persons(frame)
                
                # Dibujar detecciones
                frame_with_detections = self.draw_detections(frame, detections)
                
                # Información en pantalla
                fps_current = 1.0 / self.metrics['inference_times'][-1] if self.metrics['inference_times'] else 0
                self.metrics['fps_history'].append(fps_current)
                
                info_text = [
                    f"Frame: {frame_count + 1}/{total_frames}",
                    f"Personas detectadas: {len(detections)}",
                    f"FPS: {fps_current:.1f}"
                ]
                
                y_offset = 30
                for text in info_text:
                    cv2.putText(frame_with_detections, text, (10, y_offset),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    y_offset += 30
                
                # Guardar frame
                if writer:
                    writer.write(frame_with_detections)
                
                # Mostrar frame
                if display:
                    cv2.imshow('Person Detection', frame_with_detections)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\n⚠️ Procesamiento interrumpido por el usuario")
                        break
                
                frame_count += 1
                
                # Progreso
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100 if total_frames > 0 else 0
                    print(f"   Progreso: {progress:.1f}% ({frame_count} frames procesados)")
        
        finally:
            # Liberar recursos
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
        
        # Calcular métricas finales
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        avg_detections = self.metrics['total_detections'] / frame_count if frame_count > 0 else 0
        
        print(f"\n✅ Procesamiento completado")
        print(f"   Tiempo total: {total_time:.2f}s")
        print(f"   FPS promedio: {avg_fps:.2f}")
        print(f"   Detecciones promedio por frame: {avg_detections:.2f}")
        
        return {
            'total_frames': frame_count,
            'total_time': total_time,
            'avg_fps': avg_fps,
            'total_detections': self.metrics['total_detections'],
            'avg_detections_per_frame': avg_detections
        }
    
    def get_metrics(self):
        """Retorna las métricas acumuladas"""
        return self.metrics

def main():
    """
    Función principal para demostración
    """
    print("=" * 60)
    print("  DETECTOR DE PERSONAS CON YOLO")
    print("=" * 60)
    
    # Inicializar detector
    detector = PersonDetector(
        model_name='yolov8n.pt',  # Modelo rápido
        conf_threshold=0.5,
        device='auto'
    )
    
    # Opciones de entrada
    print("\n📂 Opciones de entrada:")
    print("   1. Video de archivo")
    print("   2. Webcam")
    
    choice = input("\nSelecciona opción [1/2]: ")
    
    if choice == '1':
        video_path = input("Ruta del video: ")
        output_path = 'output/videos/detections_output.mp4'
    else:
        video_path = 'webcam'
        output_path = None
    
    # Procesar video
    metrics = detector.process_video(
        video_path=video_path,
        output_path=output_path,
        display=True
    )
    
    print("\n📊 Métricas finales:")
    for key, value in metrics.items():
        print(f"   {key}: {value}")

if __name__ == "__main__":
    main()