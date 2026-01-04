"""
Script para evaluar el sistema con dataset MOT Challenge
Compara predicciones con ground truth y calcula todas las métricas
"""

import cv2
import numpy as np
from pathlib import Path
import pandas as pd
from tqdm import tqdm

from detector import PersonDetector
from tracker import DeepSORT
from evaluation import (DetectionEvaluator, TrackingEvaluator, 
                       PerformanceAnalyzer, generate_evaluation_report)

class MOTDatasetLoader:
    """
    Cargador de datos del formato MOT Challenge
    """
    def __init__(self, sequence_path):
        """
        Args:
            sequence_path: Ruta a secuencia MOT (ej: MOT16/train/MOT16-02)
        """
        self.sequence_path = Path(sequence_path)
        self.img_dir = self.sequence_path / 'img1'
        self.gt_file = self.sequence_path / 'gt' / 'gt.txt'
        
        # Verificar archivos
        if not self.img_dir.exists():
            raise FileNotFoundError(f"No se encontró: {self.img_dir}")
        if not self.gt_file.exists():
            raise FileNotFoundError(f"No se encontró: {self.gt_file}")
        
        # Cargar ground truth
        self.load_ground_truth()
        
        # Listar imágenes
        self.image_files = sorted(self.img_dir.glob('*.jpg'))
        print(f"✅ Dataset cargado: {len(self.image_files)} frames")
    
    def load_ground_truth(self):
        """
        Carga el archivo ground truth
        Formato MOT: <frame>, <id>, <x>, <y>, <width>, <height>, <conf>, <class>, <visibility>
        """
        # Leer CSV
        df = pd.read_csv(self.gt_file, header=None)
        df.columns = ['frame', 'id', 'x', 'y', 'width', 'height', 
                     'conf', 'class', 'visibility']
        
        # Filtrar solo personas (class 1) y consideradas válidas (conf 1)
        df = df[(df['class'] == 1) & (df['conf'] == 1)]
        
        # Agrupar por frame
        self.ground_truth = {}
        for frame_id, group in df.groupby('frame'):
            boxes = []
            for _, row in group.iterrows():
                # Convertir de [x, y, w, h] a [x1, y1, x2, y2]
                x1 = row['x']
                y1 = row['y']
                x2 = x1 + row['width']
                y2 = y1 + row['height']
                track_id = row['id']
                boxes.append([x1, y1, x2, y2, track_id])
            
            self.ground_truth[int(frame_id)] = np.array(boxes)
        
        print(f"   Ground truth: {len(self.ground_truth)} frames anotados")
    
    def get_frame(self, frame_id):
        """
        Obtiene un frame y su ground truth
        
        Args:
            frame_id: Número de frame (1-indexed como MOT)
            
        Returns:
            frame: Imagen BGR
            gt_boxes: Array de ground truth [x1, y1, x2, y2, id]
        """
        # Cargar imagen (frame_id es 1-indexed)
        if frame_id - 1 >= len(self.image_files):
            return None, None
        
        img_path = self.image_files[frame_id - 1]
        frame = cv2.imread(str(img_path))
        
        if frame is None:
            return None, None
        
        # Obtener ground truth
        gt_boxes = self.ground_truth.get(frame_id, np.empty((0, 5)))
        
        return frame, gt_boxes
    
    def __len__(self):
        return len(self.image_files)

def evaluate_on_mot_sequence(sequence_path, 
                             detector_model='yolov8n.pt',
                             conf_threshold=0.5,
                             visualize=False,
                             save_video=False):
    """
    Evalúa el sistema en una secuencia MOT completa
    
    Args:
        sequence_path: Ruta a la secuencia MOT
        detector_model: Modelo YOLO
        conf_threshold: Umbral de confianza
        visualize: Mostrar visualización
        save_video: Guardar video con resultados
        
    Returns:
        report: Diccionario con todas las métricas
    """
    print("\n" + "=" * 70)
    print("  EVALUACIÓN EN DATASET MOT CHALLENGE")
    print("=" * 70)
    print(f"\n📂 Secuencia: {sequence_path}\n")
    
    # Cargar dataset
    dataset = MOTDatasetLoader(sequence_path)
    
    # Inicializar sistema
    print("🔧 Inicializando sistema...")
    detector = PersonDetector(
        model_name=detector_model,
        conf_threshold=conf_threshold
    )
    tracker = DeepSORT(max_age=30, min_hits=3, iou_threshold=0.3)
    
    # Inicializar evaluadores
    det_evaluator = DetectionEvaluator(iou_threshold=0.5)
    track_evaluator = TrackingEvaluator()
    perf_analyzer = PerformanceAnalyzer()
    
    # Configurar salida de video
    writer = None
    if save_video:
        output_path = Path(f"output/videos/evaluation_{Path(sequence_path).name}.mp4")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        sample_frame, _ = dataset.get_frame(1)
        height, width = sample_frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, 30, (width, height))
        print(f"💾 Guardando video en: {output_path}")
    
    # Procesar frames
    print("\n⏳ Procesando frames...\n")
    
    import time
    for frame_id in tqdm(range(1, len(dataset) + 1)):
        # Obtener frame y GT
        frame, gt_boxes = dataset.get_frame(frame_id)
        
        if frame is None:
            break
        
        # Medir tiempo
        start_time = time.time()
        
        # 1. DETECCIÓN
        detections = detector.detect_persons(frame)
        
        # 2. SEGUIMIENTO
        tracks = tracker.update(detections[:, :5] if len(detections) > 0 else np.empty((0, 5)))
        
        processing_time = time.time() - start_time
        fps = 1.0 / processing_time if processing_time > 0 else 0
        
        # 3. EVALUACIÓN
        # Solo bboxes para evaluación de detección (sin track_id)
        det_boxes = detections[:, :5] if len(detections) > 0 else np.empty((0, 5))
        gt_det_boxes = gt_boxes[:, :4] if len(gt_boxes) > 0 else np.empty((0, 4))
        
        det_evaluator.add_frame(det_boxes, gt_det_boxes)
        
        # Tracks completos para evaluación de tracking
        track_evaluator.add_frame(tracks, gt_boxes)
        
        # Rendimiento
        perf_analyzer.add_measurement(fps, processing_time)
        
        # 4. VISUALIZACIÓN
        if visualize or save_video:
            frame_vis = frame.copy()
            
            # Dibujar GT en verde
            for gt_box in gt_boxes:
                x1, y1, x2, y2, gt_id = map(int, gt_box)
                cv2.rectangle(frame_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame_vis, f'GT:{gt_id}', (x1, y1-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Dibujar predicciones en azul
            for track in tracks:
                x1, y1, x2, y2, track_id = map(int, track)
                cv2.rectangle(frame_vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame_vis, f'ID:{track_id}', (x1, y2+15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            # Info
            cv2.putText(frame_vis, f'Frame: {frame_id} | FPS: {fps:.1f}', 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            if writer:
                writer.write(frame_vis)
            
            if visualize:
                cv2.imshow('Evaluation', frame_vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    
    # Liberar recursos
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    
    # CALCULAR MÉTRICAS FINALES
    print("\n📊 Calculando métricas finales...\n")
    
    # Métricas de detección
    det_metrics = det_evaluator.compute_precision_recall()
    det_metrics['mAP@0.5'] = det_evaluator.compute_ap()
    
    # Métricas de tracking
    track_metrics = track_evaluator.compute_mota_motp()
    
    # Métricas de rendimiento
    perf_metrics = perf_analyzer.get_statistics()
    
    # Generar reporte
    report = generate_evaluation_report(
        det_metrics, 
        track_metrics, 
        perf_metrics,
        output_path=f"output/metrics/mot_evaluation_{Path(sequence_path).name}.json"
    )
    
    # Generar gráficas
    perf_analyzer.plot_performance(
        save_path=f"output/metrics/performance_{Path(sequence_path).name}.png"
    )
    
    return report

def evaluate_multiple_sequences(sequences, **kwargs):
    """
    Evalúa múltiples secuencias y promedia resultados
    
    Args:
        sequences: Lista de rutas a secuencias
        **kwargs: Argumentos para evaluate_on_mot_sequence
    """
    print("\n" + "=" * 70)
    print(f"  EVALUACIÓN EN {len(sequences)} SECUENCIAS")
    print("=" * 70)
    
    all_reports = []
    
    for seq_path in sequences:
        try:
            report = evaluate_on_mot_sequence(seq_path, **kwargs)
            all_reports.append(report)
        except Exception as e:
            print(f"❌ Error en {seq_path}: {e}")
            continue
    
    if not all_reports:
        print("❌ No se pudo evaluar ninguna secuencia")
        return
    
    # Promediar métricas
    print("\n" + "=" * 70)
    print("  RESULTADOS PROMEDIO")
    print("=" * 70)
    
    avg_metrics = {
        'detection': {},
        'tracking': {},
        'performance': {'fps': {}, 'processing_time_ms': {}}
    }
    
    # Promediar cada métrica
    for key in all_reports[0]['detection'].keys():
        if isinstance(all_reports[0]['detection'][key], (int, float)):
            values = [r['detection'][key] for r in all_reports]
            avg_metrics['detection'][key] = round(np.mean(values), 4)
    
    for key in all_reports[0]['tracking'].keys():
        if isinstance(all_reports[0]['tracking'][key], (int, float)):
            values = [r['tracking'][key] for r in all_reports]
            avg_metrics['tracking'][key] = round(np.mean(values), 4)
    
    for category in ['fps', 'processing_time_ms']:
        for stat in ['mean', 'std', 'min', 'max']:
            values = [r['performance'][category][stat] for r in all_reports]
            avg_metrics['performance'][category][stat] = round(np.mean(values), 2)
    
    print("\n🔍 DETECCIÓN (promedio):")
    for key, value in avg_metrics['detection'].items():
        print(f"   {key}: {value}")
    
    print("\n🎯 SEGUIMIENTO (promedio):")
    for key, value in avg_metrics['tracking'].items():
        print(f"   {key}: {value}")
    
    print("\n⚡ RENDIMIENTO (promedio):")
    for category, metrics in avg_metrics['performance'].items():
        print(f"   {category}:")
        for key, value in metrics.items():
            print(f"      {key}: {value}")
    
    return avg_metrics

def main():
    """
    Función principal de ejemplo
    """
    # Opción 1: Evaluar una secuencia
    sequence_path = "datasets/MOT16/train/MOT16-02"
    
    # Verificar si existe
    if not Path(sequence_path).exists():
        print(f"❌ No se encontró: {sequence_path}")
        print("\n💡 Opciones:")
        print("   1. Descarga MOT16: python download_datasets.py")
        print("   2. O especifica otra ruta en el código")
        return
    
    # Evaluar
    report = evaluate_on_mot_sequence(
        sequence_path=sequence_path,
        detector_model='yolov8n.pt',
        conf_threshold=0.5,
        visualize=False,  # True para ver en tiempo real
        save_video=True
    )
    
    # Opción 2: Evaluar múltiples secuencias
    # sequences = [
    #     "datasets/MOT16/train/MOT16-02",
    #     "datasets/MOT16/train/MOT16-04",
    #     "datasets/MOT16/train/MOT16-05"
    # ]
    # avg_report = evaluate_multiple_sequences(sequences, visualize=False)

if __name__ == "__main__":
    main()