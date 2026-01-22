"""
モデルの raw 出力を確認するスクリプト
standardize_detection_result 前の生データを表示
"""

import torch
import numpy as np
import cv2
from pathlib import Path
from config import COCO_CLASSES, DEVICE

print("="*80)
print("モデルの Raw クラスID出力確認")
print("="*80)

# 動画から最初のフレームを取得
video_files = list(Path('.').glob('*.mp4')) + list(Path('.').glob('*.avi'))
if not video_files:
    print("動画ファイルが見つかりません")
    exit(1)

video_path = str(video_files[0])
print(f"\n使用動画: {video_path}")

cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()
cap.release()

if not ret:
    print("フレーム取得失敗")
    exit(1)

# フレームをテンソルに変換
from utils import preprocess_frame
frame_tensor = preprocess_frame(frame)

print(f"フレームサイズ: {frame.shape} → テンソル: {frame_tensor.shape}")

# テストするモデル
models = [
    ('Faster R-CNN', 'model_rcnn', 'FasterRCNNDetector', {}),
    ('SSD', 'model_ssd', 'SSDDetector', {}),
    ('DETR', 'model_detr', 'DETRDetector', {}),
    ('YOLO v8x', 'model_yolo', 'YOLODetector', {'variant': 'yolov8x'}),
]

for model_name, module_name, class_name, kwargs in models:
    try:
        print(f"\n{'='*60}")
        print(f"【{model_name}】")
        print(f"{'='*60}")
        
        module = __import__(module_name)
        DetectorClass = getattr(module, class_name)
        detector = DetectorClass(device=DEVICE, confidence_threshold=0.5, **kwargs)
        
        # _detect_frame を直接呼ぶ場合のため、推論結果を取得
        if model_name == 'Faster R-CNN':
            print("\nFaster R-CNN の internal 処理:")
            print("- 入力: [C, H, W] テンソル")
            frame_batch = frame_tensor.unsqueeze(0)
            frame_batch = frame_batch.to(DEVICE)
            with torch.no_grad():
                predictions = detector.model(frame_batch)
            pred = predictions[0]
            print(f"- 出力boxes形状: {pred['boxes'].shape}")
            print(f"- 出力labelsの型: {pred['labels'].dtype}")
            print(f"- 出力labelsの値: {pred['labels'].cpu().unique().tolist()}")
            if len(pred['labels']) > 0:
                print(f"- 出力labels (最初の10): {pred['labels'][:10].cpu().tolist()}")
                print(f"- 出力scores (最初の10): {pred['scores'][:10].cpu().tolist()}")
            print("- クラスID体系: COCO互換 (0=background, 1=person, 2=bicycle, 3=car, ...)")
            
        elif model_name == 'SSD':
            print("\nSSD の internal 処理:")
            frame_batch = frame_tensor.unsqueeze(0)
            frame_batch = frame_batch.to(DEVICE)
            with torch.no_grad():
                predictions = detector.model(frame_batch)
            print(f"- 出力型: {type(predictions)}")
            if isinstance(predictions, dict):
                print(f"- キー: {predictions.keys()}")
            print("- クラスID体系: COCO互換 (0=background, 1=person, 2=bicycle, 3=car, ...)")
            
        elif model_name == 'DETR':
            print("\nDETR の internal 処理:")
            print("- 入力前処理: transformersのImageProcessor使用")
            print("- 出力形式: logits と boxes")
            print("- クラスID体系: COCO互換 (0-90)")
            
        elif model_name == 'YOLO v8x':
            print("\nYOLO の internal 処理:")
            image_np = (frame_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
            results = detector.model.predict(source=image_np, conf=0.5, verbose=False)
            result = results[0]
            boxes = result.boxes
            print(f"- 検出数: {len(boxes)}")
            print(f"- boxes.cls の型: {boxes.cls.dtype}")
            print(f"- boxes.cls (raw): {boxes.cls.cpu().tolist()}")
            print("- クラスID体系: YOLO (背景なし)")
            print("  ID 0=person, ID 1=bicycle, ID 2=car, ...")
            print("- 変換処理: +1 して COCO互換に")
            print(f"- 変換後ID: {(boxes.cls.cpu().long() + 1).tolist()}")
        
        print()
        
    except Exception as e:
        print(f"エラー: {e}")
        import traceback
        traceback.print_exc()

print("="*80)
print("分析完了")
print("="*80)
