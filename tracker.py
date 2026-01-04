"""
Implementación de DeepSORT para seguimiento multi-objeto
Basado en el paper "Simple Online and Realtime Tracking with a Deep Association Metric"
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter
from collections import deque
import cv2

class KalmanBoxTracker:
    """
    Tracker de Kalman Filter para bounding boxes
    Predice la posición futura basándose en el movimiento pasado
    """
    count = 0  # Contador global de IDs
    
    def __init__(self, bbox):
        """
        Inicializa el tracker con un bounding box inicial
        
        Args:
            bbox: [x1, y1, x2, y2] coordenadas del bounding box
        """
        # Definir filtro de Kalman con movimiento constante
        # Estado: [x_centro, y_centro, área, ratio, vx, vy, va, vr]
        self.kf = KalmanFilter(dim_x=8, dim_z=4)
        
        # Matriz de transición de estado (modelo de velocidad constante)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0, 0],  # x = x + vx
            [0, 1, 0, 0, 0, 1, 0, 0],  # y = y + vy
            [0, 0, 1, 0, 0, 0, 1, 0],  # área = área + va
            [0, 0, 0, 1, 0, 0, 0, 1],  # ratio = ratio + vr
            [0, 0, 0, 0, 1, 0, 0, 0],  # vx permanece
            [0, 0, 0, 0, 0, 1, 0, 0],  # vy permanece
            [0, 0, 0, 0, 0, 0, 1, 0],  # va permanece
            [0, 0, 0, 0, 0, 0, 0, 1]   # vr permanece
        ])
        
        # Matriz de observación (solo observamos posición, no velocidad)
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0]
        ])
        
        # Covarianza del ruido de medición
        self.kf.R *= 10.0
        
        # Covarianza del proceso
        self.kf.P[4:, 4:] *= 1000.0  # Alta incertidumbre en velocidad inicial
        self.kf.P *= 10.0
        
        # Covarianza del ruido del proceso
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        
        # Inicializar estado con el bbox
        self.kf.x[:4] = self._bbox_to_z(bbox)
        
        # Atributos del tracker
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = deque(maxlen=30)  # Historial de posiciones
        self.hits = 0  # Número de detecciones asociadas
        self.hit_streak = 0  # Racha de detecciones consecutivas
        self.age = 0  # Edad del tracker
    
    def _bbox_to_z(self, bbox):
        """
        Convierte bbox [x1, y1, x2, y2] a formato de medición [x, y, s, r]
        donde x,y es el centro, s es el área y r es el aspect ratio
        """
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w / 2.0
        y = bbox[1] + h / 2.0
        s = w * h  # Área
        r = w / float(h) if h != 0 else 1  # Aspect ratio
        return np.array([x, y, s, r]).reshape((4, 1))
    
    def _z_to_bbox(self, z):
        """
        Convierte medición [x, y, s, r] a bbox [x1, y1, x2, y2]
        """
        w = np.sqrt(z[2] * z[3])
        h = z[2] / w if w != 0 else 1
        x1 = z[0] - w / 2.0
        y1 = z[1] - h / 2.0
        x2 = z[0] + w / 2.0
        y2 = z[1] + h / 2.0
        return np.array([x1, y1, x2, y2]).reshape((1, 4))
    
    def update(self, bbox):
        """
        Actualiza el estado con una nueva detección
        """
        self.time_since_update = 0
        self.history = deque(maxlen=30)
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self._bbox_to_z(bbox))
    
    def predict(self):
        """
        Predice el siguiente estado
        """
        # Asegurar que el área no sea negativa
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] = 0
        
        self.kf.predict()
        self.age += 1
        
        if self.time_since_update > 0:
            self.hit_streak = 0
        
        self.time_since_update += 1
        self.history.append(self._z_to_bbox(self.kf.x[:4]))
        
        return self.history[-1]
    
    def get_state(self):
        """
        Retorna el bbox actual estimado
        """
        return self._z_to_bbox(self.kf.x[:4])

class DeepSORT:
    """
    Implementación de DeepSORT para seguimiento multi-objeto
    """
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        """
        Args:
            max_age: Frames máximos sin detección antes de eliminar tracker
            min_hits: Detecciones mínimas antes de confirmar tracker
            iou_threshold: Umbral de IoU para asociación
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []  # Lista de trackers activos
        self.frame_count = 0
    
    def _iou(self, bbox1, bbox2):
        """
        Calcula Intersection over Union entre dos bounding boxes
        
        Args:
            bbox1, bbox2: Arrays [x1, y1, x2, y2]
            
        Returns:
            iou: Valor entre 0 y 1
        """
        # Coordenadas de intersección
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        # Área de intersección
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        
        # Áreas de cada bbox
        bbox1_area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        bbox2_area = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        
        # IoU
        union_area = bbox1_area + bbox2_area - inter_area
        iou = inter_area / union_area if union_area > 0 else 0
        
        return iou
    
    def _associate_detections_to_trackers(self, detections, trackers):
        """
        Asigna detecciones a trackers existentes usando algoritmo húngaro
        
        Args:
            detections: Array Nx4 de detecciones [x1, y1, x2, y2]
            trackers: Array Mx4 de predicciones de trackers
            
        Returns:
            matches: Array de pares (detection_idx, tracker_idx)
            unmatched_detections: Índices de detecciones sin match
            unmatched_trackers: Índices de trackers sin match
        """
        if len(trackers) == 0:
            return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0,), dtype=int)
        
        # Matriz de costos basada en IoU
        iou_matrix = np.zeros((len(detections), len(trackers)), dtype=np.float32)
        
        for d, det in enumerate(detections):
            for t, trk in enumerate(trackers):
                iou_matrix[d, t] = self._iou(det, trk)
        
        # Resolver asignación usando algoritmo húngaro
        # Convertimos a problema de minimización (1 - IoU)
        cost_matrix = 1 - iou_matrix
        
        if cost_matrix.size > 0:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            matched_indices = np.array(list(zip(row_ind, col_ind)))
        else:
            matched_indices = np.empty((0, 2), dtype=int)
        
        # Filtrar matches con IoU bajo
        matches = []
        for m in matched_indices:
            if iou_matrix[m[0], m[1]] < self.iou_threshold:
                continue
            matches.append(m.reshape(1, 2))
        
        if len(matches) == 0:
            matches = np.empty((0, 2), dtype=int)
        else:
            matches = np.concatenate(matches, axis=0)
        
        # Encontrar detecciones y trackers sin match
        unmatched_detections = []
        for d in range(len(detections)):
            if d not in matches[:, 0]:
                unmatched_detections.append(d)
        
        unmatched_trackers = []
        for t in range(len(trackers)):
            if t not in matches[:, 1]:
                unmatched_trackers.append(t)
        
        return matches, np.array(unmatched_detections), np.array(unmatched_trackers)
    
    def update(self, detections):
        """
        Actualiza los trackers con nuevas detecciones
        
        Args:
            detections: Array Nx5 [x1, y1, x2, y2, confidence]
            
        Returns:
            tracks: Lista de tracks activos [x1, y1, x2, y2, track_id]
        """
        self.frame_count += 1
        
        # Predecir nuevas localizaciones de trackers existentes
        trks = np.zeros((len(self.trackers), 4))
        to_del = []
        
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()[0]
            trks[t] = pos
            if np.any(np.isnan(pos)):
                to_del.append(t)
        
        # Eliminar trackers con predicciones inválidas
        for t in reversed(to_del):
            self.trackers.pop(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        
        # Asociar detecciones con trackers
        dets = detections[:, :4] if len(detections) > 0 else np.empty((0, 4))
        matched, unmatched_dets, unmatched_trks = self._associate_detections_to_trackers(dets, trks)
        
        # Actualizar trackers matched
        for m in matched:
            self.trackers[m[1]].update(dets[m[0]])
        
        # Crear nuevos trackers para detecciones sin match
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i])
            self.trackers.append(trk)
        
        # Retornar tracks activos
        ret = []
        for trk in self.trackers:
            # Solo retornar si cumple criterios de confirmación
            if trk.time_since_update < 1 and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                d = trk.get_state()[0]
                ret.append(np.concatenate((d, [trk.id])).reshape(1, -1))
        
        # Eliminar trackers muertos
        self.trackers = [t for t in self.trackers if t.time_since_update < self.max_age]
        
        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 5))

def draw_tracks(frame, tracks, color_palette=None):
    """
    Dibuja los tracks en el frame
    
    Args:
        frame: Imagen BGR
        tracks: Array de tracks [x1, y1, x2, y2, track_id]
        color_palette: Diccionario {track_id: (B, G, R)}
    """
    if color_palette is None:
        color_palette = {}
    
    frame_tracked = frame.copy()
    
    for track in tracks:
        x1, y1, x2, y2, track_id = track
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        track_id = int(track_id)
        
        # Color único por ID
        if track_id not in color_palette:
            np.random.seed(track_id)
            color_palette[track_id] = tuple(np.random.randint(0, 255, 3).tolist())
        
        color = color_palette[track_id]
        
        # Dibujar bounding box
        cv2.rectangle(frame_tracked, (x1, y1), (x2, y2), color, 2)
        
        # Etiqueta con ID
        label = f'ID: {track_id}'
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        
        # Fondo para texto
        cv2.rectangle(frame_tracked,
                     (x1, y1 - label_size[1] - 10),
                     (x1 + label_size[0], y1),
                     color, -1)
        
        # Texto
        cv2.putText(frame_tracked, label, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame_tracked, color_palette

# Ejemplo de uso
if __name__ == "__main__":
    print("✅ Módulo DeepSORT cargado correctamente")
    print("   Usa 'main_tracker.py' para ejecutar el sistema completo")