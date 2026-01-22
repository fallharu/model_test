"""
検出結果の分析と比較を行うモジュール
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any
from collections import defaultdict


class DetectionAnalyzer:
    """検出結果の分析器"""
    
    def __init__(self):
        """初期化制"""
        self.results = defaultdict(list)
        self.summary_stats = {}
        # フレームごとの検知状況を記録
        self.frame_detection_status = defaultdict(lambda: defaultdict(bool))
    
    def add_result(self, model_name: str, frame_idx: int, detection_result: Dict[str, Any]):
        """
        検出結果を追加
        
        Args:
            model_name: モデル名
            frame_idx: フレームインデックス
            detection_result: 検出結果
        """
        # フレームごとの検知状況を記録（検知があったかどうか）
        has_detection = len(detection_result['labels']) > 0
        self.frame_detection_status[model_name][frame_idx] = has_detection
        
        # 車と自転車を分類
        for i, label in enumerate(detection_result['labels']):
            self.results[model_name].append({
                'frame_idx': frame_idx,
                'class': label,
                'bbox': detection_result['bboxes'][i],
                'score': detection_result['scores'][i],
                'bbox_height': detection_result['bbox_heights'][i],
                'bbox_area': detection_result['bbox_areas'][i]
            })
    
    def get_detection_counts(self) -> pd.DataFrame:
        """
        検知数のカウントを取得
        
        Returns:
            モデル別・クラス別の検出数データフレーム
        """
        counts = []
        
        for model_name, detections in self.results.items():
            df = pd.DataFrame(detections)
            if df.empty:
                counts.append({
                    'model': model_name,
                    'car_count': 0,
                    'bicycle_count': 0,
                    'total_count': 0
                })
            else:
                car_count = len(df[df['class'] == 'car'])
                bicycle_count = len(df[df['class'] == 'bicycle'])
                counts.append({
                    'model': model_name,
                    'car_count': car_count,
                    'bicycle_count': bicycle_count,
                    'total_count': car_count + bicycle_count
                })
        
        return pd.DataFrame(counts)
    
    def get_bbox_height_stats(self) -> pd.DataFrame:
        """
        Y軸長さ（BBOX高さ）の統計を取得
        
        Returns:
            モデル別・クラス別のBBOX高さ統計データフレーム
        """
        stats = []
        
        for model_name, detections in self.results.items():
            df = pd.DataFrame(detections)
            if df.empty:
                continue
            
            for class_name in ['car', 'bicycle']:
                class_df = df[df['class'] == class_name]
                if class_df.empty:
                    continue
                
                heights = class_df['bbox_height'].values
                stats.append({
                    'model': model_name,
                    'class': class_name,
                    'mean': np.mean(heights),
                    'median': np.median(heights),
                    'std': np.std(heights),
                    'min': np.min(heights),
                    'max': np.max(heights),
                    'count': len(heights)
                })
        
        return pd.DataFrame(stats)
    
    def get_bbox_area_stats(self) -> pd.DataFrame:
        """
        BBOXサイズ（面積）の統計を取得
        
        Returns:
            モデル別・クラス別のBBOX面積統計データフレーム
        """
        stats = []
        
        for model_name, detections in self.results.items():
            df = pd.DataFrame(detections)
            if df.empty:
                continue
            
            for class_name in ['car', 'bicycle']:
                class_df = df[df['class'] == class_name]
                if class_df.empty:
                    continue
                
                areas = class_df['bbox_area'].values
                stats.append({
                    'model': model_name,
                    'class': class_name,
                    'mean': np.mean(areas),
                    'median': np.median(areas),
                    'std': np.std(areas),
                    'min': np.min(areas),
                    'max': np.max(areas),
                    'count': len(areas)
                })
        
        return pd.DataFrame(stats)
    
    def get_processing_times(self, timing_data: Dict[str, List[float]]) -> pd.DataFrame:
        """
        処理時間の統計を取得
        
        Args:
            timing_data: モデル名をキーとした処理時間リスト
            
        Returns:
            モデル別の処理時間統計データフレーム
        """
        stats = []
        
        for model_name, times in timing_data.items():
            if not times:
                continue
            
            stats.append({
                'model': model_name,
                'mean_time': np.mean(times),
                'median_time': np.median(times),
                'std_time': np.std(times),
                'total_time': np.sum(times),
                'frame_count': len(times)
            })
        
        return pd.DataFrame(stats)
    
    def get_all_detections_df(self) -> pd.DataFrame:
        """
        全検出結果をデータフレームとして取得
        
        Returns:
            全検出結果のデータフレーム
        """
        all_data = []
        
        for model_name, detections in self.results.items():
            for det in detections:
                all_data.append({
                    'model': model_name,
                    'frame_idx': det['frame_idx'],
                    'class': det['class'],
                    'x1': det['bbox'][0],
                    'y1': det['bbox'][1],
                    'x2': det['bbox'][2],
                    'y2': det['bbox'][3],
                    'score': det['score'],
                    'bbox_height': det['bbox_height'],
                    'bbox_area': det['bbox_area']
                })
        
        return pd.DataFrame(all_data)
    
    def get_detection_frame_stats(self) -> pd.DataFrame:
        """
        検知フレーム数の統計を取得
        
        Returns:
            モデル別の検知フレーム数統計データフレーム
        """
        stats = []
        
        for model_name, frame_status in self.frame_detection_status.items():
            total_frames = len(frame_status)
            detected_frames = sum(1 for has_det in frame_status.values() if has_det)
            detection_rate = (detected_frames / total_frames * 100) if total_frames > 0 else 0
            
            stats.append({
                'model': model_name,
                'total_frames': total_frames,
                'detected_frames': detected_frames,
                'detection_rate': detection_rate
            })
        
        return pd.DataFrame(stats)
    
    def get_frame_detection_timeline(self) -> pd.DataFrame:
        """
        フレームごとの検知状況のタイムラインを取得
        
        Returns:
            フレームごとの各モデルの検知状況データフレーム
        """
        # 全フレーム番号を収集
        all_frames = set()
        for frame_status in self.frame_detection_status.values():
            all_frames.update(frame_status.keys())
        
        all_frames = sorted(all_frames)
        
        # タイムラインデータを作成
        timeline_data = []
        for frame_idx in all_frames:
            row = {'frame_idx': frame_idx}
            for model_name in self.frame_detection_status.keys():
                row[model_name] = self.frame_detection_status[model_name].get(frame_idx, False)
            timeline_data.append(row)
        
        return pd.DataFrame(timeline_data)
    
    def get_detection_count_timeline(self) -> pd.DataFrame:
        """
        フレームごとの検知数の時系列データを取得
        
        Returns:
            フレームごとの各モデルの検知数データフレーム
        """
        timeline_data = []
        
        for model_name, detections in self.results.items():
            df = pd.DataFrame(detections)
            if df.empty:
                continue
            
            # フレームごとにグループ化
            for frame_idx in df['frame_idx'].unique():
                frame_df = df[df['frame_idx'] == frame_idx]
                car_count = len(frame_df[frame_df['class'] == 'car'])
                bicycle_count = len(frame_df[frame_df['class'] == 'bicycle'])
                
                timeline_data.append({
                    'frame_idx': frame_idx,
                    'model': model_name,
                    'car_count': car_count,
                    'bicycle_count': bicycle_count,
                    'total_count': car_count + bicycle_count
                })
        
        return pd.DataFrame(timeline_data)
    
    def get_confidence_timeline(self) -> pd.DataFrame:
        """
        フレームごとの平均検知信頼度の時系列データを取得
        
        Returns:
            フレームごとの各モデルの平均信頼度データフレーム
        """
        timeline_data = []
        
        for model_name, detections in self.results.items():
            df = pd.DataFrame(detections)
            if df.empty:
                continue
            
            # フレームごとにグループ化
            for frame_idx in df['frame_idx'].unique():
                frame_df = df[df['frame_idx'] == frame_idx]
                mean_confidence = frame_df['score'].mean()
                
                timeline_data.append({
                    'frame_idx': frame_idx,
                    'model': model_name,
                    'mean_confidence': mean_confidence
                })
        
        return pd.DataFrame(timeline_data)
    
    def get_confidence_stats(self) -> pd.DataFrame:
        """
        検知信頼度の統計を取得
        
        Returns:
            モデル別・クラス別の信頼度統計データフレーム
        """
        stats = []
        
        for model_name, detections in self.results.items():
            df = pd.DataFrame(detections)
            if df.empty:
                continue
            
            for class_name in ['car', 'bicycle']:
                class_df = df[df['class'] == class_name]
                if class_df.empty:
                    continue
                
                scores = class_df['score'].values
                stats.append({
                    'model': model_name,
                    'class': class_name,
                    'mean': np.mean(scores),
                    'median': np.median(scores),
                    'std': np.std(scores),
                    'min': np.min(scores),
                    'max': np.max(scores),
                    'count': len(scores)
                })
        
        return pd.DataFrame(stats)
    
    def create_summary_report(self, timing_data: Dict[str, List[float]]) -> Dict[str, pd.DataFrame]:
        """
        サマリーレポートを作成
        
        Args:
            timing_data: 処理時間データ
            
        Returns:
            各種統計データフレームの辞書
        """
        return {
            'detection_counts': self.get_detection_counts(),
            'bbox_height_stats': self.get_bbox_height_stats(),
            'bbox_area_stats': self.get_bbox_area_stats(),
            'processing_times': self.get_processing_times(timing_data),
            'all_detections': self.get_all_detections_df(),
            'detection_frame_stats': self.get_detection_frame_stats(),
            'frame_detection_timeline': self.get_frame_detection_timeline(),
            'detection_count_timeline': self.get_detection_count_timeline(),
            'confidence_timeline': self.get_confidence_timeline(),
            'confidence_stats': self.get_confidence_stats()
        }


if __name__ == "__main__":
    # テスト
    analyzer = DetectionAnalyzer()
    
    # テストデータを追加
    test_result = {
        'bboxes': [[100, 100, 200, 200], [300, 150, 400, 250]],
        'labels': ['car', 'bicycle'],
        'scores': [0.95, 0.87],
        'bbox_heights': [100, 100],
        'bbox_areas': [10000, 10000]
    }
    
    analyzer.add_result('SSD', 0, test_result)
    
    print("検知数:")
    print(analyzer.get_detection_counts())
