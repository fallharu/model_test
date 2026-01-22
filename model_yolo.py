"""
YOLOシリーズ（v8x, v11x, 26x）の実装
"""

import torch
from ultralytics import YOLO
from detector_base import DetectorBase
from config import COCO_CLASSES, TARGET_CLASSES, DEVICE, MODEL_CONFIG
from utils import standardize_detection_result
from typing import Dict, Any
import os


class YOLODetector(DetectorBase):
    """YOLO検出器 (v8x, v11x, 26x対応)"""
    
    def __init__(self, variant: str = 'yolov8x', device: str = DEVICE, confidence_threshold: float = 0.5):
        """
        初期化
        
        Args:
            variant: モデルのバリエーション ('yolov8x', 'yolov11x', 'yolo26x')
            device: 使用デバイス
            confidence_threshold: 信頼度閾値
        """
        super().__init__(device, confidence_threshold)
        self.variant = variant
        self.config = MODEL_CONFIG.get(variant)
        if not self.config:
            raise ValueError(f"未知のYOLOバリアント: {variant}")
            
        self.model_name = self.config['name']
        self.weights_path = self.config['weights']
        
        # modelsディレクトリの確認
        os.makedirs(os.path.dirname(self.weights_path), exist_ok=True)
        
        self.load_model()
    
    def load_model(self):
        """YOLOモデルをロード（ローカルにない場合はダウンロードして指定パスに保存）"""
        print(f"[{self.model_name}] モデルをロード中...")
        
        try:
            # ローカルファイルが存在するか確認
            if os.path.exists(self.weights_path):
                print(f"[{self.model_name}] ローカルファイルから読み込み: {self.weights_path}")
                self.model = YOLO(self.weights_path)
            else:
                # ローカルにない場合は自動ダウンロード
                print(f"[{self.model_name}] モデルをダウンロード中...")
                model_name = f"{self.variant}.pt"
                self.model = YOLO(model_name)
                
                # ultralyticsは自動的にキャッシュに保存するため、明示的な保存は不要
                print(f"[{self.model_name}] モデルのダウンロードが完了しました")
                
        except Exception as e:
            print(f"[{self.model_name}] {self.variant}のロードに失敗しました: {e}")
            print(f"[{self.model_name}] 代替としてYOLOv8xを使用します")
            # フォールバック: YOLOv8x
            try:
                self.model = YOLO("yolov8x.pt")
                self.model_name = f"{self.model_name} (YOLOv8xで代替)"
            except Exception as fallback_error:
                print(f"[{self.model_name}] フォールバックも失敗しました: {fallback_error}")
                raise
            
        self.model.to(self.device)
        print(f"[{self.model_name}] モデルのロードが完了しました (Device: {self.device})")
    
    def _detect_frame(self, frame_tensor: torch.Tensor) -> Dict[str, Any]:
        """
        1フレームの検出を実行
        
        Args:
            frame_tensor: フレームテンソル [C, H, W]
            
        Returns:
            標準化された検出結果
        """
        # torch tensorからnumpyに変換（ultralyticsはnumpy配列またはPIL画像を期待するため）
        # [C, H, W] -> [H, W, C]
        image_np = (frame_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
        
        # 推論
        results = self.model.predict(
            source=image_np,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False
        )
        
        # 結果を取得
        result = results[0]
        boxes = result.boxes
        
        # BBOX座標, ラベル, スコアを抽出
        raw_boxes = boxes.xyxy.cpu()
        # Ultralyticsは背景(0)を含まないため、+1して背景ありのCOCO基準に合わせる
        raw_labels = boxes.cls.cpu().long() + 1
        raw_scores = boxes.conf.cpu()
        
        # 標準フォーマットに変換
        # YOLOのクラスIDはCOCO互換（0: person, 1: bicycle, 2: car...）
        # config.py の COCO_CLASSES とマッピングを確認
        res = standardize_detection_result(
            raw_boxes, raw_labels, raw_scores, COCO_CLASSES, TARGET_CLASSES
        )
        
        return res


if __name__ == "__main__":
    # テスト
    import cv2
    from utils import preprocess_frame
    
    print(f"YOLODetectorのテストを開始します... (Device: {DEVICE})")
    
    # ダミー画像でテスト
    test_image = torch.rand(3, 640, 640)
    
    for v in ['yolov8x', 'yolov11x', 'yolo26x']:
        try:
            detector = YOLODetector(variant=v, device=DEVICE, confidence_threshold=0.5)
            result = detector.predict(test_image)
            print(f"[{v}] 検出結果: {len(result['bboxes'])}個のオブジェクト")
            print(f"[{v}] 処理時間: {result['processing_time']:.3f}秒")
        except Exception as e:
            print(f"[{v}] テスト中にエラー: {e}")
