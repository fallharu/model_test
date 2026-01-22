"""
SSDモデルの実装
"""

import torch
import torchvision
from torchvision.models.detection import ssd300_vgg16, SSD300_VGG16_Weights
from detector_base import DetectorBase
from config import COCO_CLASSES, TARGET_CLASSES
from utils import standardize_detection_result
from typing import Dict, Any


class SSDDetector(DetectorBase):
    """SSD300検出器"""
    
    def __init__(self, device: str = 'cpu', confidence_threshold: float = 0.5):
        """
        初期化
        
        Args:
            device: 使用デバイス
            confidence_threshold: 信頼度閾値
        """
        super().__init__(device, confidence_threshold)
        self.model_name = "SSD300 VGG16"
        self.load_model()
    
    def load_model(self):
        """事前学習済みSSDモデルをロード"""
        print(f"[{self.model_name}] モデルをロード中...")
        weights = SSD300_VGG16_Weights.DEFAULT
        self.model = ssd300_vgg16(weights=weights)
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"[{self.model_name}] モデルのロードが完了しました")
    
    def _detect_frame(self, frame_tensor: torch.Tensor) -> Dict[str, Any]:
        """
        1フレームの検出を実行
        
        Args:
            frame_tensor: フレームテンソル [C, H, W]
            
        Returns:
            標準化された検出結果
        """
        # バッチ次元を追加
        if frame_tensor.dim() == 3:
            frame_tensor = frame_tensor.unsqueeze(0)
        
        # デバイスに移動
        frame_tensor = self.to_device(frame_tensor)
        
        # 推論
        with torch.no_grad():
            predictions = self.model(frame_tensor)
        
        # 結果を取得
        pred = predictions[0]
        boxes = pred['boxes'].cpu()
        labels = pred['labels'].cpu()
        scores = pred['scores'].cpu()
        
        # 信頼度でフィルタリング
        boxes, labels, scores = self.filter_by_confidence(boxes, labels, scores)
        
        # 標準フォーマットに変換
        result = standardize_detection_result(
            boxes, labels, scores, COCO_CLASSES, TARGET_CLASSES
        )
        
        return result


if __name__ == "__main__":
    # テスト
    import cv2
    from utils import preprocess_frame
    
    print("SSDDetectorのテストを開始します...")
    
    # ダミー画像でテスト
    test_image = torch.rand(3, 300, 300)
    
    detector = SSDDetector(device='cpu', confidence_threshold=0.5)
    result = detector.predict(test_image)
    
    print(f"検出結果: {len(result['bboxes'])}個のオブジェクト")
    print(f"処理時間: {result['processing_time']:.3f}秒")
