"""
全モデルを低信頼度で実行して検出効率を比較
"""

import cv2
import torch
from pathlib import Path
from config import DEVICE
from utils import preprocess_frame

print("="*80)
print("全モデル低信頼度テスト（0.1）")
print("="*80)

# 動画から最初のフレームを取得
video_files = list(Path('.').glob('*.mp4')) + list(Path('.').glob('*.avi'))
if not video_files:
    print("動画ファイルが見つかりません")
    exit(1)

video_path = str(video_files[0])
cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()
cap.release()

if not ret:
    print("フレーム取得失敗")
    exit(1)

frame_tensor = preprocess_frame(frame)

models_to_test = [
    ('Faster R-CNN', 'model_rcnn', 'FasterRCNNDetector', {}),
    ('YOLO v8x', 'model_yolo', 'YOLODetector', {'variant': 'yolov8x'}),
    ('YOLO v26x', 'model_yolo', 'YOLODetector', {'variant': 'yolo26x'}),
]

print(f"\n使用フレーム: {frame.shape}\n")

for display_name, module_name, class_name, kwargs in models_to_test:
    try:
        print(f"{'='*60}")
        print(f"【{display_name}】")
        print(f"{'='*60}")
        
        module = __import__(module_name)
        DetectorClass = getattr(module, class_name)
        
        # 信頼度0.1でテスト
        detector = DetectorClass(device=DEVICE, confidence_threshold=0.1, **kwargs)
        result = detector.predict(frame_tensor)
        
        print(f"\n検出数: {len(result['labels'])}")
        
        if result['labels']:
            car_count = sum(1 for l in result['labels'] if l == 'car')
            bicycle_count = sum(1 for l in result['labels'] if l == 'bicycle')
            other_count = len(result['labels']) - car_count - bicycle_count
            
            print(f"  車: {car_count}個")
            print(f"  自転車: {bicycle_count}個")
            if other_count > 0:
                print(f"  その他: {other_count}個")
            
            # スコア統計
            print(f"\nスコア統計:")
            scores = result['scores']
            print(f"  範囲: {min(scores):.3f} - {max(scores):.3f}")
            print(f"  平均: {sum(scores)/len(scores):.3f}")
            
            # クラス別スコア統計
            car_scores = [s for label, s in zip(result['labels'], result['scores']) if label == 'car']
            bicycle_scores = [s for label, s in zip(result['labels'], result['scores']) if label == 'bicycle']
            
            if car_scores:
                print(f"  車スコア: {min(car_scores):.3f} - {max(car_scores):.3f}")
            if bicycle_scores:
                print(f"  自転車スコア: {min(bicycle_scores):.3f} - {max(bicycle_scores):.3f}")
            else:
                print(f"  自転車スコア: 検出なし")
        else:
            print("  検出なし")
        
        print()
        
    except Exception as e:
        print(f"エラー: {e}")
        import traceback
        traceback.print_exc()

print("="*80)
print("【まとめ】")
print("="*80)
print("\n1. 各モデルの車検出数を確認")
print("2. 自転車の検出有無を確認")
print("3. 信頼度0.1でも自転車が0の場合、動画に自転車が映っていない可能性が高い")
print("="*80)
