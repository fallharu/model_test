"""
物体検出器の基底クラス
"""

from abc import ABC, abstractmethod
import time
import torch
from typing import Dict, Any, List
import numpy as np


class DetectorBase(ABC):
    """物体検出器の基底クラス"""
    
    def __init__(self, device: str = 'cpu', confidence_threshold: float = 0.5):
        """
        初期化
        
        Args:
            device: 使用デバイス ('cpu' or 'cuda')
            confidence_threshold: 信頼度閾値
        """
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.model_name = "Base Detector"
        
    @abstractmethod
    def load_model(self):
        """モデルをロード（サブクラスで実装）"""
        pass
    
    @abstractmethod
    def _detect_frame(self, frame_tensor: torch.Tensor) -> Dict[str, Any]:
        """
        1フレームの検出を実行（サブクラスで実装）
        
        Args:
            frame_tensor: フレームテンソル [C, H, W] or [1, C, H, W]
            
        Returns:
            検出結果（boxes, labels, scores）
        """
        pass
    
    def detect_with_timing(self, frame_tensor: torch.Tensor) -> tuple:
        """
        検出を実行し、処理時間も測定
        
        Args:
            frame_tensor: フレームテンソル
            
        Returns:
            (検出結果, 処理時間)
        """
        start_time = time.time()
        result = self._detect_frame(frame_tensor)
        elapsed_time = time.time() - start_time
        
        return result, elapsed_time
    
    def get_model_name(self) -> str:
        """モデル名を取得"""
        return self.model_name
    
    def set_confidence_threshold(self, threshold: float):
        """信頼度閾値を設定"""
        self.confidence_threshold = threshold
    
    def filter_by_confidence(self, boxes: torch.Tensor, labels: torch.Tensor, 
                            scores: torch.Tensor) -> tuple:
        """
        信頼度閾値でフィルタリング
        
        Args:
            boxes: BBOX座標 [N, 4]
            labels: ラベル [N]
            scores: スコア [N]
            
        Returns:
            フィルタリング後の (boxes, labels, scores)
        """
        mask = scores >= self.confidence_threshold
        return boxes[mask], labels[mask], scores[mask]
    
    def to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        """テンソルをデバイスに移動"""
        return tensor.to(self.device)
    
    @torch.no_grad()
    def predict(self, frame_tensor: torch.Tensor) -> Dict[str, Any]:
        """
        予測を実行（外部インターフェース）
        
        Args:
            frame_tensor: フレームテンソル
            
        Returns:
            検出結果と処理時間を含む辞書
        """
        if self.model is None:
            raise RuntimeError("モデルがロードされていません。load_model()を先に実行してください。")
        
        self.model.eval()
        result, elapsed_time = self.detect_with_timing(frame_tensor)
        result['processing_time'] = elapsed_time
        result['model_name'] = self.model_name
        
        return result
