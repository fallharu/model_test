"""
実際の動画フレームでクラスID検証
動画ファイルから最初のフレームを取得して各モデルでテスト
"""

import cv2
import torch
import os
from pathlib import Path
from config import COCO_CLASSES, TARGET_CLASSES, DEVICE
from utils import preprocess_frame

print("="*80)
print("実動画フレームでのクラスID検証")
print("="*80)

print("\n【設定情報】")
print(f"対象クラス: {TARGET_CLASSES}")
print(f"対象クラスID: {set(TARGET_CLASSES.values())}")

# 動画ファイルを探す
print("\n【動画ファイル探索】")
video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
video_files = []

for ext in video_extensions:
    video_files.extend(Path('.').glob(f'*{ext}'))

if not video_files:
    print("動画ファイルが見つかりません")
    exit(1)

video_path = str(video_files[0])
print(f"使用する動画: {video_path}")

# 動画から最初のフレームを取得
cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()
cap.release()

if not ret:
    print("フレーム読み込みに失敗")
    exit(1)

print(f"フレームサイズ: {frame.shape}")

# フレームをテンソルに変換
frame_tensor = preprocess_frame(frame)
print(f"テンソルサイズ: {frame_tensor.shape}")

# テストするモデル
models_to_test = [
    ('Faster R-CNN', 'model_rcnn', 'FasterRCNNDetector', {}),
    ('SSD', 'model_ssd', 'SSDDetector', {}),
    ('EfficientDet', 'model_efficientdet', 'EfficientDetDetector', {}),
    ('DETR', 'model_detr', 'DETRDetector', {}),
    ('RT-DETR', 'model_rtdetr', 'RTDETRDetector', {}),
    ('YOLOv8x', 'model_yolo', 'YOLODetector', {'variant': 'yolov8x'}),
]

print("\n【モデルテスト】\n")

for display_name, module_name, class_name, kwargs in models_to_test:
    try:
        print(f"{'='*60}")
        print(f"テスト中: {display_name}")
        print(f"{'='*60}")
        
        # 動的インポート
        module = __import__(module_name)
        DetectorClass = getattr(module, class_name)
        
        # モデルを初期化
        detector = DetectorClass(device=DEVICE, confidence_threshold=0.3, **kwargs)
        
        # 検出を実行
        result = detector.predict(frame_tensor)
        
        print(f"\n検出結果:")
        print(f"  検出数: {len(result['labels'])}")
        
        if result['labels']:
            print(f"  ラベル: {result['labels']}")
            print(f"  スコア: {[f'{s:.3f}' for s in result['scores']]}")
        else:
            print(f"  (検出なし)")
        
        print()
        
    except Exception as e:
        print(f"エラー: {e}")
        import traceback
        traceback.print_exc()
        print()

print("="*80)
print("テスト完了")
print("="*80)
