"""
動画処理エンジン
"""

import cv2
import torch
from typing import Dict, List, Callable
from tqdm import tqdm
import numpy as np

from utils import preprocess_frame, get_video_info
from analyzer import DetectionAnalyzer
from collections import defaultdict


class VideoProcessor:
    """動画処理エンジン"""
    
    def __init__(self, video_path: str):
        """
        初期化
        
        Args:
            video_path: 動画ファイルパス
        """
        self.video_path = video_path
        self.video_info = get_video_info(video_path)
        self.detectors = {}
        self.analyzer = DetectionAnalyzer()
        self.timing_data = defaultdict(list)
    
    def add_detector(self, name: str, detector):
        """
        検出器を追加
        
        Args:
            name: 検出器名
            detector: 検出器インスタンス
        """
        self.detectors[name] = detector
    
    def process_video(self, skip_frames: int = 1, max_frames: int = None, 
                     progress_callback: Callable = None) -> Dict:
        """
        動画を処理
        
        Args:
            skip_frames: フレームスキップ間隔
            max_frames: 最大処理フレーム数
            progress_callback: 進捗コールバック関数(current, total)
            
        Returns:
            処理結果の辞書
        """
        cap = cv2.VideoCapture(self.video_path)
        total_frames = self.video_info['total_frames']
        
        if max_frames:
            total_frames = min(total_frames, max_frames)
        
        frame_idx = 0
        processed_frames = 0
        
        print(f"\n動画処理を開始: {self.video_path}")
        print(f"総フレーム数: {total_frames}, スキップ間隔: {skip_frames}")
        print(f"使用モデル: {list(self.detectors.keys())}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx >= total_frames:
                break
            
            # フレームスキップ
            if frame_idx % skip_frames != 0:
                frame_idx += 1
                continue
            
            # フレーム前処理
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
            
            # 各検出器で処理
            for detector_name, detector in self.detectors.items():
                try:
                    result = detector.predict(frame_tensor)
                    
                    # 結果を記録
                    self.analyzer.add_result(detector_name, frame_idx, result)
                    self.timing_data[detector_name].append(result['processing_time'])
                    
                except Exception as e:
                    print(f"[エラー] {detector_name} でフレーム{frame_idx}の処理に失敗: {e}")
            
            processed_frames += 1
            frame_idx += 1
            
            # 進捗コールバック
            if progress_callback:
                progress_callback(processed_frames, total_frames // skip_frames)
        
        cap.release()
        
        print(f"\n処理完了: {processed_frames}フレームを処理しました")
        
        # サマリーレポートを作成
        summary_report = self.analyzer.create_summary_report(self.timing_data)
        
        return {
            'summary_report': summary_report,
            'processed_frames': processed_frames,
            'video_info': self.video_info
        }


if __name__ == "__main__":
    # テスト
    print("VideoProcessorのテストを実行します")
    # 実際の動画ファイルでテストする場合はここにコードを追加
