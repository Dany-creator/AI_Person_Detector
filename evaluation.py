"""
Sistema de Evaluación de Métricas
Implementa mAP (detección), MOTA/MOTP (tracking), y análisis de rendimiento
"""

import numpy as np
from collections import defaultdict
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

class DetectionEvaluator:
    """
    Evaluador de métricas de detección (mAP, Precision, Recall)
    """
    def __init__(self, iou_threshold=0.5):
        """
        Args:
            iou_threshold: Umbral de IoU para considerar un True Positive
        """
        self.iou_threshold = iou_threshold
        self.predictions = []  # Lista de predicciones por frame
        self.ground_truths = []  # Lista de ground truth por frame
    
    def _compute_iou(self, box1, box2):
        """Calcula IoU entre dos bounding boxes"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    def add_frame(self, predictions, ground_truths):
        """
        Añade predicciones y ground truth de un frame
        
        Args:
            predictions: Lista de [x1, y1, x2, y2, confidence]
            ground_truths: Lista de [x1, y1, x2, y2]
        """
        self.predictions.append(predictions)
        self.ground_truths.append(ground_truths)
    
    def compute_precision_recall(self):
        """
        Calcula Precision y Recall en todos los frames
        
        Returns:
            precision: Precisión promedio
            recall: Recall promedio
            f1_score: F1-Score
        """
        total_tp = 0  # True Positives
        total_fp = 0  # False Positives
        total_fn = 0  # False Negatives
        
        for preds, gts in zip(self.predictions, self.ground_truths):
            if len(preds) == 0 and len(gts) == 0:
                continue
            
            if len(gts) == 0:
                # Todas las predicciones son FP
                total_fp += len(preds)
                continue
            
            if len(preds) == 0:
                # Todas las GT son FN
                total_fn += len(gts)
                continue
            
            # Calcular matriz de IoU
            iou_matrix = np.zeros((len(preds), len(gts)))
            for i, pred in enumerate(preds):
                for j, gt in enumerate(gts):
                    iou_matrix[i, j] = self._compute_iou(pred[:4], gt)
            
            # Matching greedy: asignar cada predicción al GT con mayor IoU
            matched_gts = set()
            
            # Ordenar predicciones por confianza (descendente)
            pred_indices = np.argsort([-p[4] for p in preds])
            
            for pred_idx in pred_indices:
                max_iou = 0
                max_gt_idx = -1
                
                for gt_idx in range(len(gts)):
                    if gt_idx not in matched_gts:
                        iou = iou_matrix[pred_idx, gt_idx]
                        if iou > max_iou:
                            max_iou = iou
                            max_gt_idx = gt_idx
                
                if max_iou >= self.iou_threshold:
                    total_tp += 1
                    matched_gts.add(max_gt_idx)
                else:
                    total_fp += 1
            
            # GTs no matched son FN
            total_fn += len(gts) - len(matched_gts)
        
        # Calcular métricas
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1_score': round(f1_score, 4),
            'true_positives': total_tp,
            'false_positives': total_fp,
            'false_negatives': total_fn
        }
    
    def compute_ap(self):
        """
        Calcula Average Precision (AP)
        Usa interpolación de 11 puntos
        
        Returns:
            ap: Average Precision
        """
        # Aplanar todas las predicciones y GTs
        all_preds = []
        all_gts_count = 0
        
        for frame_idx, (preds, gts) in enumerate(zip(self.predictions, self.ground_truths)):
            for pred in preds:
                all_preds.append({
                    'frame': frame_idx,
                    'bbox': pred[:4],
                    'confidence': pred[4]
                })
            all_gts_count += len(gts)
        
        if len(all_preds) == 0 or all_gts_count == 0:
            return 0.0
        
        # Ordenar por confianza
        all_preds = sorted(all_preds, key=lambda x: x['confidence'], reverse=True)
        
        # Calcular TP/FP para cada predicción
        tp = np.zeros(len(all_preds))
        fp = np.zeros(len(all_preds))
        matched_gts = defaultdict(set)
        
        for i, pred in enumerate(all_preds):
            frame_idx = pred['frame']
            gts = self.ground_truths[frame_idx]
            
            max_iou = 0
            max_gt_idx = -1
            
            for gt_idx, gt in enumerate(gts):
                if gt_idx not in matched_gts[frame_idx]:
                    iou = self._compute_iou(pred['bbox'], gt)
                    if iou > max_iou:
                        max_iou = iou
                        max_gt_idx = gt_idx
            
            if max_iou >= self.iou_threshold:
                tp[i] = 1
                matched_gts[frame_idx].add(max_gt_idx)
            else:
                fp[i] = 1
        
        # Calcular precision/recall acumulado
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        recalls = tp_cumsum / all_gts_count
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
        
        # Interpolación de 11 puntos
        ap = 0
        for t in np.linspace(0, 1, 11):
            # Máxima precisión para recall >= t
            precisions_above = precisions[recalls >= t]
            if len(precisions_above) > 0:
                ap += np.max(precisions_above)
        
        ap /= 11
        
        return round(ap, 4)

class TrackingEvaluator:
    """
    Evaluador de métricas de tracking (MOTA, MOTP, ID Switches)
    """
    def __init__(self):
        self.frames_data = []  # Lista de (predictions, ground_truths) por frame
    
    def add_frame(self, predicted_tracks, ground_truth_tracks):
        """
        Añade información de un frame
        
        Args:
            predicted_tracks: Lista de [x1, y1, x2, y2, track_id]
            ground_truth_tracks: Lista de [x1, y1, x2, y2, gt_id]
        """
        self.frames_data.append({
            'predictions': predicted_tracks,
            'ground_truths': ground_truth_tracks
        })
    
    def _compute_iou(self, box1, box2):
        """Calcula IoU"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    def compute_mota_motp(self, iou_threshold=0.5):
        """
        Calcula MOTA (Multiple Object Tracking Accuracy) y MOTP
        
        MOTA = 1 - (FN + FP + IDS) / GT
        MOTP = IoU promedio de matches
        
        Returns:
            dict con MOTA, MOTP, FN, FP, IDS
        """
        total_fn = 0  # Falsos Negativos (objetos no detectados)
        total_fp = 0  # Falsos Positivos (detecciones incorrectas)
        total_ids = 0  # ID Switches (cambios de identidad)
        total_gt = 0  # Total de objetos GT
        
        total_iou = 0  # Suma de IoU para MOTP
        total_matches = 0
        
        # Mapeo de GT ID a predicted ID en frame anterior
        prev_matches = {}
        
        for frame_data in self.frames_data:
            preds = frame_data['predictions']
            gts = frame_data['ground_truths']
            
            total_gt += len(gts)
            
            if len(gts) == 0:
                total_fp += len(preds)
                continue
            
            if len(preds) == 0:
                total_fn += len(gts)
                continue
            
            # Matriz de IoU
            iou_matrix = np.zeros((len(preds), len(gts)))
            for i, pred in enumerate(preds):
                for j, gt in enumerate(gts):
                    iou_matrix[i, j] = self._compute_iou(pred[:4], gt[:4])
            
            # Matching usando Hungarian algorithm (simplificado)
            matched_pairs = []
            unmatched_preds = set(range(len(preds)))
            unmatched_gts = set(range(len(gts)))
            
            # Greedy matching por mayor IoU
            while True:
                if len(unmatched_preds) == 0 or len(unmatched_gts) == 0:
                    break
                
                max_iou = 0
                max_pair = None
                
                for i in unmatched_preds:
                    for j in unmatched_gts:
                        if iou_matrix[i, j] > max_iou:
                            max_iou = iou_matrix[i, j]
                            max_pair = (i, j)
                
                if max_iou >= iou_threshold:
                    matched_pairs.append(max_pair)
                    unmatched_preds.remove(max_pair[0])
                    unmatched_gts.remove(max_pair[1])
                    
                    total_iou += max_iou
                    total_matches += 1
                else:
                    break
            
            # Contar ID switches
            current_matches = {}
            for pred_idx, gt_idx in matched_pairs:
                gt_id = int(gts[gt_idx][4])
                pred_id = int(preds[pred_idx][4])
                current_matches[gt_id] = pred_id
                
                # Si este GT estaba matched antes con otro pred_id
                if gt_id in prev_matches and prev_matches[gt_id] != pred_id:
                    total_ids += 1
            
            prev_matches = current_matches
            
            # FN y FP
            total_fn += len(unmatched_gts)
            total_fp += len(unmatched_preds)
        
        # Calcular métricas
        mota = 1 - (total_fn + total_fp + total_ids) / total_gt if total_gt > 0 else 0
        motp = total_iou / total_matches if total_matches > 0 else 0
        
        return {
            'MOTA': round(mota, 4),
            'MOTP': round(motp, 4),
            'false_negatives': total_fn,
            'false_positives': total_fp,
            'id_switches': total_ids,
            'total_ground_truths': total_gt,
            'total_matches': total_matches
        }

class PerformanceAnalyzer:
    """
    Analizador de rendimiento del sistema
    """
    def __init__(self):
        self.fps_history = []
        self.processing_times = []
        self.memory_usage = []
    
    def add_measurement(self, fps, processing_time, memory_mb=None):
        """Añade una medición"""
        self.fps_history.append(fps)
        self.processing_times.append(processing_time)
        if memory_mb:
            self.memory_usage.append(memory_mb)
    
    def get_statistics(self):
        """Calcula estadísticas de rendimiento"""
        return {
            'fps': {
                'mean': round(np.mean(self.fps_history), 2),
                'std': round(np.std(self.fps_history), 2),
                'min': round(np.min(self.fps_history), 2),
                'max': round(np.max(self.fps_history), 2)
            },
            'processing_time_ms': {
                'mean': round(np.mean(self.processing_times) * 1000, 2),
                'std': round(np.std(self.processing_times) * 1000, 2),
                'min': round(np.min(self.processing_times) * 1000, 2),
                'max': round(np.max(self.processing_times) * 1000, 2)
            }
        }
    
    def plot_performance(self, save_path='output/metrics/performance_plot.png'):
        """Genera gráficas de rendimiento"""
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # FPS a lo largo del tiempo
        axes[0].plot(self.fps_history, linewidth=1, alpha=0.7)
        axes[0].axhline(np.mean(self.fps_history), color='r', 
                       linestyle='--', label=f'Media: {np.mean(self.fps_history):.1f}')
        axes[0].set_xlabel('Frame')
        axes[0].set_ylabel('FPS')
        axes[0].set_title('Frames por Segundo (FPS)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Tiempo de procesamiento
        processing_ms = [t * 1000 for t in self.processing_times]
        axes[1].plot(processing_ms, linewidth=1, alpha=0.7, color='orange')
        axes[1].axhline(np.mean(processing_ms), color='r',
                       linestyle='--', label=f'Media: {np.mean(processing_ms):.1f}ms')
        axes[1].set_xlabel('Frame')
        axes[1].set_ylabel('Tiempo (ms)')
        axes[1].set_title('Tiempo de Procesamiento por Frame')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Guardar
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Gráfica guardada en: {save_path}")
        
        plt.close()

def generate_evaluation_report(detection_metrics, tracking_metrics, performance_metrics, 
                               output_path='output/metrics/evaluation_report.json'):
    """
    Genera un reporte completo de evaluación
    
    Args:
        detection_metrics: Métricas de detección
        tracking_metrics: Métricas de tracking
        performance_metrics: Métricas de rendimiento
        output_path: Ruta para guardar el reporte
    """
    report = {
        'detection': detection_metrics,
        'tracking': tracking_metrics,
        'performance': performance_metrics,
        'summary': {
            'detection_quality': 'Good' if detection_metrics.get('f1_score', 0) > 0.7 else 'Needs Improvement',
            'tracking_quality': 'Good' if tracking_metrics.get('MOTA', 0) > 0.5 else 'Needs Improvement',
            'realtime_capable': performance_metrics['fps']['mean'] >= 15
        }
    }
    
    # Guardar
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n📄 Reporte guardado en: {output_path}")
    
    # Imprimir resumen
    print("\n" + "=" * 60)
    print("  REPORTE DE EVALUACIÓN")
    print("=" * 60)
    
    print("\n🔍 DETECCIÓN:")
    for key, value in detection_metrics.items():
        print(f"   {key}: {value}")
    
    print("\n🎯 SEGUIMIENTO:")
    for key, value in tracking_metrics.items():
        print(f"   {key}: {value}")
    
    print("\n⚡ RENDIMIENTO:")
    for category, metrics in performance_metrics.items():
        print(f"   {category}:")
        for key, value in metrics.items():
            print(f"      {key}: {value}")
    
    print("\n📋 RESUMEN:")
    for key, value in report['summary'].items():
        print(f"   {key}: {value}")
    
    print("\n" + "=" * 60)
    
    return report

# Ejemplo de uso
if __name__ == "__main__":
    print("✅ Módulo de evaluación cargado")
    print("   Importa las clases para evaluar tu sistema")