"""
全モデル統合BBOX動画生成モジュール
"""

import cv2
import numpy as np
from typing import Dict, List, Any
from tqdm import tqdm
import os


class VideoGenerator:
    """BBOX付き動画生成クラス"""
    
    # モデルごとの色設定（BGR形式）
    MODEL_COLORS = {
        'SSD300': (0, 255, 0),                          # 緑
        'Faster R-CNN ResNet50 FPN': (255, 0, 0),      # 青
        'EfficientDet-D0': (0, 0, 255),                 # 赤
        'DETR ResNet50': (255, 255, 0),                 # シアン
        'RT-DETR ResNet50': (255, 0, 255),              # マゼンタ
        'YOLOv8x': (0, 255, 255),                       # 黄色
        'YOLOv11x': (128, 0, 128),                      # 紫
        'YOLOv26x': (255, 128, 0),                      # オレンジ
    }
    
    # 凡例の位置オプション
    LEGEND_POSITIONS = {
        'top-right': 'right-top',
        'top-left': 'left-top',
        'bottom-right': 'right-bottom',
        'bottom-left': 'left-bottom',
        'middle-right': 'right-middle',
        'middle-left': 'left-middle',
        'top-center': 'center-top',
        'bottom-center': 'center-bottom'
    }
    
    def __init__(self, output_dir: str = 'output'):
        """
        初期化
        
        Args:
            output_dir: 出力ディレクトリ
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def create_annotated_video(self, video_path: str, all_detections_df, 
                               output_filename: str = 'annotated_video.mp4',
                               legend_position: str = 'top-right',
                               progress_callback=None) -> str:
        """
        全モデルの検知結果を統合したBBOX付き動画を生成
        
        Args:
            video_path: 元動画のパス
            all_detections_df: 全検出結果のDataFrame
            output_filename: 出力ファイル名
            legend_position: 凡例の位置
            progress_callback: 進捗コールバック関数
            
        Returns:
            生成された動画のパス
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"動画ファイルを開けません: {video_path}")
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        output_path = os.path.join(self.output_dir, output_filename)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_idx = 0
        processed_frames = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_detections = all_detections_df[all_detections_df['frame_idx'] == frame_idx]
            annotated_frame = self._draw_detections(frame, frame_detections)
            annotated_frame = self._draw_legend_on_frame(annotated_frame, legend_position)
            
            out.write(annotated_frame)
            frame_idx += 1
            processed_frames += 1
            
            if progress_callback and processed_frames % 10 == 0:
                progress_callback(processed_frames, total_frames)
        
        cap.release()
        out.release()
        return output_path
    
    def _draw_legend_on_frame(self, frame: np.ndarray, position: str) -> np.ndarray:
        output = frame.copy()
        height, width = frame.shape[:2]
        legend_width = 200
        line_height = 25
        legend_height = line_height * (len(self.MODEL_COLORS) + 1)
        margin = 10
        
        if 'right' in position: x_start = width - legend_width - margin
        elif 'left' in position: x_start = margin
        elif 'center' in position: x_start = (width - legend_width) // 2
        else: x_start = width - legend_width - margin
        
        if 'top' in position: y_start = margin
        elif 'bottom' in position: y_start = height - legend_height - margin
        elif 'middle' in position: y_start = (height - legend_height) // 2
        else: y_start = margin
        
        overlay = output.copy()
        cv2.rectangle(overlay, (x_start - 5, y_start - 5), 
                     (x_start + legend_width + 5, y_start + legend_height + 5), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.7, output, 0.3, 0, output)
        
        y_offset = y_start + 20
        cv2.putText(output, "Models:", (x_start, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += line_height
        for model_name, color in self.MODEL_COLORS.items():
            cv2.rectangle(output, (x_start, y_offset - 15), (x_start + 20, y_offset - 2), color, -1)
            cv2.rectangle(output, (x_start, y_offset - 15), (x_start + 20, y_offset - 2), (255, 255, 255), 1)
            cv2.putText(output, model_name[:15], (x_start + 25, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            y_offset += line_height
        return output
    
    def _draw_detections(self, frame: np.ndarray, detections) -> np.ndarray:
        output = frame.copy()
        label_positions = {
            'SSD300': 'top-left',
            'Faster R-CNN ResNet50 FPN': 'top-right',
            'EfficientDet-D0': 'bottom-left',
            'DETR ResNet50': 'bottom-right',
            'RT-DETR ResNet50': 'left',
            'YOLOv8x': 'right',
            'YOLOv11x': 'top',
            'YOLOv26x': 'bottom',
        }
        for _, detection in detections.iterrows():
            model = detection['model']
            x1, y1, x2, y2 = int(detection['x1']), int(detection['y1']), int(detection['x2']), int(detection['y2'])
            class_name, score = detection['class'], detection['score']
            color = self.MODEL_COLORS.get(model, (255, 255, 255))
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            label = f"{model[:10]}: {class_name} {score:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_w, label_h = label_size
            pos = label_positions.get(model, 'top-left')
            if pos == 'top-left': label_x, label_y, bg_y1, bg_y2 = x1, y1 - 5, y1 - label_h - 10, y1
            elif pos == 'top-right': label_x, label_y, bg_y1, bg_y2 = x2 - label_w, y1 - 5, y1 - label_h - 10, y1
            elif pos == 'bottom-left': label_x, label_y, bg_y1, bg_y2 = x1, y2 + label_h + 5, y2, y2 + label_h + 10
            elif pos == 'bottom-right': label_x, label_y, bg_y1, bg_y2 = x2 - label_w, y2 + label_h + 5, y2, y2 + label_h + 10
            elif pos == 'left': label_x, label_y, bg_y1, bg_y2 = x1 - label_w - 5, y1 + label_h, y1, y1 + label_h + 5
            elif pos == 'right': label_x, label_y, bg_y1, bg_y2 = x2 + 5, y1 + label_h, y1, y1 + label_h + 5
            elif pos == 'top': label_x, label_y, bg_y1, bg_y2 = x1 + (x2 - x1 - label_w) // 2, y1 - 5, y1 - label_h - 10, y1
            elif pos == 'bottom': label_x, label_y, bg_y1, bg_y2 = x1 + (x2 - x1 - label_w) // 2, y2 + label_h + 5, y2, y2 + label_h + 10
            else: label_x, label_y, bg_y1, bg_y2 = x1, y1 - 5, y1 - label_h - 10, y1
            bg_x1, bg_x2 = max(0, label_x), min(output.shape[1], label_x + label_w)
            cv2.rectangle(output, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
            cv2.putText(output, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return output
