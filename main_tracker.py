"""
Sistema Completo de Detección y Seguimiento
Integra YOLO + DeepSORT para tracking multi-persona
"""

import cv2
import numpy as np
from pathlib import Path
import time
import json
from datetime import datetime

# Importar módulos propios
from detector import PersonDetector
from tracker import DeepSORT, draw_tracks

class PersonTrackingSystem:
    """
    Sistema completo que integra detección (YOLO) y seguimiento (DeepSORT)
    """
    def __init__(self, 
                 detector_model='yolov8n.pt',
                 conf_threshold=0.5,
                 max_age=30,
                 min_hits=3,
                 iou_threshold=0.3):
        """
        Inicializa el sistema completo
        
        Args:
            detector_model: Modelo YOLO a usar
            conf_threshold: Umbral de confianza para detecciones
            max_age: Frames sin detección antes de eliminar track
            min_hits: Detecciones mínimas para confirmar track
            iou_threshold: Umbral IoU para asociación
        """
        print("🚀 Inicializando Sistema de Tracking...")
        
        # Inicializar detector
        self.detector = PersonDetector(
            model_name=detector_model,
            conf_threshold=conf_threshold
        )
        
        # Inicializar tracker
        self.tracker = DeepSORT(
            max_age=max_age,
            min_hits=min_hits,
            iou_threshold=iou_threshold
        )
        
        # Paleta de colores para tracks
        self.color_palette = {}
        
        # Métricas del sistema
        self.metrics = {
            'total_frames': 0,
            'total_tracks': 0,
            'active_tracks': [],
            'fps_history': [],
            'processing_times': []
        }
        
        # Historial de tracks para análisis
        self.track_history = {}  # {track_id: [(frame, bbox), ...]}
        
        print("✅ Sistema inicializado correctamente\n")
    
    def process_frame(self, frame, frame_id):
        """
        Procesa un frame: detecta y trackea personas
        
        Args:
            frame: Imagen BGR
            frame_id: Número de frame
            
        Returns:
            frame_with_tracks: Frame con visualización
            tracks: Array de tracks activos
            metrics: Métricas del frame
        """
        start_time = time.time()
        
        # 1. DETECCIÓN con YOLO
        detections = self.detector.detect_persons(frame)
        
        # 2. SEGUIMIENTO con DeepSORT
        # DeepSORT espera formato [x1, y1, x2, y2, conf]
        if len(detections) > 0:
            det_input = detections[:, :5]  # Solo bbox y confianza
        else:
            det_input = np.empty((0, 5))
        
        tracks = self.tracker.update(det_input)
        
        # 3. VISUALIZACIÓN
        frame_with_tracks, self.color_palette = draw_tracks(
            frame, tracks, self.color_palette
        )
        
        # 4. ACTUALIZAR HISTORIAL
        for track in tracks:
            track_id = int(track[4])
            bbox = track[:4]
            
            if track_id not in self.track_history:
                self.track_history[track_id] = []
                self.metrics['total_tracks'] += 1
            
            self.track_history[track_id].append((frame_id, bbox.tolist()))
        
        # 5. MÉTRICAS
        processing_time = time.time() - start_time
        fps = 1.0 / processing_time if processing_time > 0 else 0
        
        self.metrics['processing_times'].append(processing_time)
        self.metrics['fps_history'].append(fps)
        self.metrics['active_tracks'].append(len(tracks))
        
        frame_metrics = {
            'frame_id': frame_id,
            'detections': len(detections),
            'active_tracks': len(tracks),
            'fps': fps,
            'processing_time': processing_time
        }
        
        return frame_with_tracks, tracks, frame_metrics
    
    def add_info_overlay(self, frame, frame_metrics, show_detailed=True):
        """
        Añade información superpuesta en el frame
        
        Args:
            frame: Imagen BGR
            frame_metrics: Métricas del frame actual
            show_detailed: Mostrar información detallada
        """
        frame_info = frame.copy()
        
        # Panel de información
        panel_height = 150 if show_detailed else 100
        panel = np.zeros((panel_height, frame.shape[1], 3), dtype=np.uint8)
        panel[:] = (40, 40, 40)  # Fondo gris oscuro
        
        # Información básica
        info_lines = [
            f"Frame: {frame_metrics['frame_id']}",
            f"Detecciones: {frame_metrics['detections']}",
            f"Tracks Activos: {frame_metrics['active_tracks']}",
            f"FPS: {frame_metrics['fps']:.1f}"
        ]
        
        if show_detailed:
            avg_fps = np.mean(self.metrics['fps_history'][-30:]) if self.metrics['fps_history'] else 0
            info_lines.extend([
                f"FPS Promedio (30f): {avg_fps:.1f}",
                f"Total Tracks: {self.metrics['total_tracks']}"
            ])
        
        # Dibujar texto
        y_offset = 25
        for line in info_lines:
            cv2.putText(panel, line, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset += 25
        
        # Combinar panel con frame
        frame_info = np.vstack([panel, frame_info])
        
        return frame_info
    
    def process_video(self, video_path, output_path=None, display=True, save_metrics=True):
        """
        Procesa un video completo
        
        Args:
            video_path: Ruta al video (o 'webcam' para cámara)
            output_path: Ruta de salida (opcional)
            display: Mostrar video en tiempo real
            save_metrics: Guardar métricas en JSON
            
        Returns:
            results: Diccionario con resultados y métricas
        """
        print(f"🎬 Procesando video: {video_path}\n")
        
        # Abrir video
        cap = cv2.VideoCapture(video_path if video_path != 'webcam' else 0)
        
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir: {video_path}")
        
        # Propiedades del video
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📹 Información del video:")
        print(f"   Resolución: {width}x{height}")
        print(f"   FPS: {fps}")
        print(f"   Total frames: {total_frames}\n")
        
        # Configurar salida
        writer = None
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Altura aumentada por panel de información
            output_height = height + 150
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(
                str(output_path), fourcc, fps, (width, output_height)
            )
            print(f"💾 Guardando resultado en: {output_path}\n")
        
        # Procesar frames
        frame_id = 0
        start_time = time.time()
        all_frame_metrics = []
        
        try:
            print("⏳ Procesando frames...")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Procesar frame
                frame_tracked, tracks, frame_metrics = self.process_frame(frame, frame_id)
                
                # Añadir overlay de información
                frame_final = self.add_info_overlay(frame_tracked, frame_metrics)
                
                # Guardar métricas del frame
                all_frame_metrics.append(frame_metrics)
                
                # Guardar en video
                if writer:
                    writer.write(frame_final)
                
                # Mostrar
                if display:
                    cv2.imshow('Person Tracking System', frame_final)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("\n⚠️ Interrumpido por usuario")
                        break
                    elif key == ord('p'):
                        cv2.waitKey(0)  # Pausar
                
                # Actualizar progreso
                frame_id += 1
                if frame_id % 30 == 0 or frame_id == total_frames:
                    progress = (frame_id / total_frames * 100) if total_frames > 0 else 0
                    avg_fps = np.mean(self.metrics['fps_history'][-30:])
                    print(f"   Frame {frame_id}/{total_frames} ({progress:.1f}%) - "
                          f"FPS: {avg_fps:.1f} - Tracks: {len(tracks)}")
        
        finally:
            # Liberar recursos
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
        
        # Calcular métricas finales
        total_time = time.time() - start_time
        results = self._compute_final_metrics(frame_id, total_time, all_frame_metrics)
        
        # Guardar métricas
        if save_metrics:
            self._save_metrics(results, output_path)
        
        # Mostrar resumen
        self._print_summary(results)
        
        return results
    
    def _compute_final_metrics(self, total_frames, total_time, frame_metrics):
        """Calcula métricas finales del procesamiento"""
        return {
            'video_info': {
                'total_frames_processed': total_frames,
                'total_time_seconds': round(total_time, 2),
                'average_fps': round(total_frames / total_time if total_time > 0 else 0, 2)
            },
            'detection_metrics': {
                'total_detections': sum(m['detections'] for m in frame_metrics),
                'avg_detections_per_frame': round(np.mean([m['detections'] for m in frame_metrics]), 2)
            },
            'tracking_metrics': {
                'total_unique_tracks': self.metrics['total_tracks'],
                'avg_active_tracks': round(np.mean(self.metrics['active_tracks']), 2),
                'max_active_tracks': max(self.metrics['active_tracks']) if self.metrics['active_tracks'] else 0
            },
            'performance_metrics': {
                'avg_processing_time_ms': round(np.mean(self.metrics['processing_times']) * 1000, 2),
                'min_fps': round(min(self.metrics['fps_history']), 2) if self.metrics['fps_history'] else 0,
                'max_fps': round(max(self.metrics['fps_history']), 2) if self.metrics['fps_history'] else 0
            },
            'track_history': {
                track_id: {
                    'frames_visible': len(history),
                    'first_frame': history[0][0],
                    'last_frame': history[-1][0]
                }
                for track_id, history in self.track_history.items()
            }
        }
    
    def _save_metrics(self, results, output_path):
        """Guarda métricas en archivo JSON"""
        if output_path:
            metrics_path = output_path.parent / f"{output_path.stem}_metrics.json"
        else:
            metrics_path = Path(f"output/metrics/tracking_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n💾 Métricas guardadas en: {metrics_path}")
    
    def _print_summary(self, results):
        """Imprime resumen de resultados"""
        print("\n" + "=" * 60)
        print("  RESUMEN DE RESULTADOS")
        print("=" * 60)
        
        print("\n📊 Video:")
        for key, value in results['video_info'].items():
            print(f"   {key}: {value}")
        
        print("\n🔍 Detección:")
        for key, value in results['detection_metrics'].items():
            print(f"   {key}: {value}")
        
        print("\n🎯 Seguimiento:")
        for key, value in results['tracking_metrics'].items():
            print(f"   {key}: {value}")
        
        print("\n⚡ Rendimiento:")
        for key, value in results['performance_metrics'].items():
            print(f"   {key}: {value}")
        
        print("\n" + "=" * 60)

def main():
    """Función principal"""
    print("=" * 60)
    print("  SISTEMA DE DETECCIÓN Y SEGUIMIENTO DE PERSONAS")
    print("  YOLO + DeepSORT")
    print("=" * 60)
    print()
    
    # Configurar sistema
    system = PersonTrackingSystem(
        detector_model='yolov8n.pt',  # yolov8n (rápido) o yolov8m (preciso)
        conf_threshold=0.5,
        max_age=30,
        min_hits=3,
        iou_threshold=0.3
    )
    
    # Seleccionar fuente
    print("📂 Selecciona fuente de video:")
    print("   1. Archivo de video")
    print("   2. Webcam")
    print("   3. Video de ejemplo del dataset")
    
    choice = input("\nOpción [1/2/3]: ").strip()
    
    if choice == '1':
        video_path = input("Ruta del video: ").strip()
        output_path = f"output/videos/tracked_{Path(video_path).stem}.mp4"
    elif choice == '2':
        video_path = 'webcam'
        output_path = None
        print("⚠️ Presiona 'q' para detener, 'p' para pausar")
    else:
        # Video de ejemplo
        video_path = "datasets/sample_videos/pedestrians.mp4"
        output_path = "output/videos/tracked_example.mp4"
        print(f"   Usando: {video_path}")
    
    # Procesar
    print()
    results = system.process_video(
        video_path=video_path,
        output_path=output_path,
        display=True,
        save_metrics=True
    )

if __name__ == "__main__":
    main()