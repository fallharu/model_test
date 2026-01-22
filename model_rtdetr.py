"""
RT-DETRモデルの実装 (最新v2 Ultralytics版)
"""

import torch
from ultralytics import RTDETR
from detector_base import DetectorBase
from config import COCO_CLASSES, TARGET_CLASSES, DEVICE, MODEL_CONFIG
from utils import standardize_detection_result
from typing import Dict, Any
import os


class RTDETRDetector(DetectorBase):
    """最新 RT-DETR v2 検出器"""
    
    def __init__(self, device: str = DEVICE, confidence_threshold: float = 0.5):
        """
        初期化
        
        Args:
            device: 使用デバイス
            confidence_threshold: 信頼度閾値
        """
        super().__init__(device, confidence_threshold)
        self.config = MODEL_CONFIG['rtdetr']
        self.model_name = self.config['name']
        self.weights_path = self.config['weights']
        
        # modelsディレクトリの確認
        os.makedirs(os.path.dirname(self.weights_path), exist_ok=True)
        
        self.load_model()
    
    def load_model(self):
        """RT-DETR v2 モデルをロード"""
        print(f"[{self.model_name}] モデルをロード中...")
        
        try:
            # まずローカルファイルが存在するか確認
            if os.path.exists(self.weights_path):
                print(f"[{self.model_name}] ローカルファイルから読み込み: {self.weights_path}")
                self.model = RTDETR(self.weights_path)
            else:
                # ローカルにない場合は自動ダウンロード
                print(f"[{self.model_name}] モデルをダウンロード中...")
                self.model = RTDETR("rtdetrv2-x.pt")
                
                # ダウンロードしたモデルを指定パスに保存
                try:
                    # ultralyticsのモデルは内部的にキャッシュに保存されるため、
                    # 明示的な保存は不要。次回以降は自動的にキャッシュから読み込まれる
                    print(f"[{self.model_name}] モデルのダウンロードが完了しました")
                except Exception as save_error:
                    print(f"[{self.model_name}] 警告: モデルの保存に失敗しましたが、処理は続行します: {save_error}")
                    
        except Exception as e:
            print(f"[{self.model_name}] RT-DETR v2のロードに失敗しました: {e}")
            print(f"[{self.model_name}] 代替として標準のRT-DETRを使用します")
            # フォールバック: 標準のRT-DETR
            self.model = RTDETR("rtdetr-l.pt")
            self.model_name = "RT-DETR-L (フォールバック)"
            
        self.model.to(self.device)
        print(f"[{self.model_name}] モデルのロードが完了しました (Device: {self.device})")
    
    def _detect_frame(self, frame_tensor: torch.Tensor) -> Dict[str, Any]:
        """
        1フレームの検出を実行
        """
        image_np = (frame_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
        
        results = self.model.predict(
            source=image_np,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False
        )
        
        result = results[0]
        boxes = result.boxes
        
        raw_boxes = boxes.xyxy.cpu()
        # Ultralyticsは背景(0)を含まないため、+1して背景ありのCOCO基準に合わせる
        raw_labels = boxes.cls.cpu().long() + 1
        raw_scores = boxes.conf.cpu()
        
        return standardize_detection_result(
            raw_boxes, raw_labels, raw_scores, COCO_CLASSES, TARGET_CLASSES
        )


if __name__ == "__main__":
    # テスト
    print("RTDETRDetectorのテストを開始します...")
    
    # ダミー画像でテスト
    test_image = torch.rand(3, 640, 640)
    
    detector = RTDETRDetector(device='cpu', confidence_threshold=0.5)
    result = detector.predict(test_image)
    
    print(f"検出結果: {len(result['bboxes'])}個のオブジェクト")
    print(f"処理時間: {result['processing_time']:.3f}秒")
