"""
DETRモデルの実装 (最新DINO版)
"""

import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from detector_base import DetectorBase
from config import TARGET_CLASSES, DEVICE, MODEL_CONFIG
from utils import standardize_detection_result
from typing import Dict, Any
import numpy as np


class DETRDetector(DetectorBase):
    """最新 DINO (DETR variant) 検出器"""
    
    def __init__(self, device: str = DEVICE, confidence_threshold: float = 0.5):
        """
        初期化
        """
        super().__init__(device, confidence_threshold)
        self.config = MODEL_CONFIG['detr']
        self.model_name = self.config['name']
        self.model_id = self.config['model_id']
        self.processor = None
        self.load_model()
    
    def load_model(self):
        """事前学習済みDINOモデルをロード"""
        print(f"[{self.model_name}] モデルをロード中 (ID: {self.model_id})...")
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForObjectDetection.from_pretrained(self.model_id)
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"[{self.model_name}] モデルのロードが完了しました")
    
    def _detect_frame(self, frame_tensor: torch.Tensor) -> Dict[str, Any]:
        """
        1フレームの検出を実行
        """
        image_np = (frame_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        
        inputs = self.processor(images=image_np, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        target_sizes = torch.tensor([image_np.shape[:2]]).to(self.device)
        results = self.processor.post_process_object_detection(
            outputs, 
            target_sizes=target_sizes,
            threshold=self.confidence_threshold
        )[0]
        
        boxes = results['boxes'].cpu()
        labels = results['labels'].cpu()
        scores = results['scores'].cpu()
        
        from config import COCO_CLASSES
        
        return standardize_detection_result(
            boxes, labels, scores, COCO_CLASSES, TARGET_CLASSES
        )


if __name__ == "__main__":
    # テスト
    print("DETRDetectorのテストを開始します...")
    
    # ダミー画像でテスト
    test_image = torch.rand(3, 800, 800)
    
    detector = DETRDetector(device='cpu', confidence_threshold=0.7)
    result = detector.predict(test_image)
    
    print(f"検出結果: {len(result['bboxes'])}個のオブジェクト")
    print(f"処理時間: {result['processing_time']:.3f}秒")
