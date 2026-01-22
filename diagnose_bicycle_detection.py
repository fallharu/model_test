"""
車と自転車の検出を詳しく診断するスクリプト
"""

import cv2
import torch
from pathlib import Path
from config import DEVICE
from utils import preprocess_frame

print("="*80)
print("車・自転車検出の詳細診断")
print("="*80)

# 動画から複数フレームを取得
video_files = list(Path('.').glob('*.mp4')) + list(Path('.').glob('*.avi'))
if not video_files:
    print("動画ファイルが見つかりません")
    exit(1)

video_path = str(video_files[0])
print(f"\n使用動画: {video_path}")

cap = cv2.VideoCapture(video_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"総フレーム数: {total_frames}")

# テストするフレーム
test_frames = [0, 100, 500, 1000, 1500] if total_frames > 1500 else [0, int(total_frames//4), int(total_frames//2)]
test_frames = [f for f in test_frames if f < total_frames]

print(f"テストフレーム: {test_frames}")

# YOLOv8xをテスト
from model_yolo import YOLODetector

print("\n【YOLOv8x 詳細検出分析】")
detector = YOLODetector(variant='yolov8x', device=DEVICE, confidence_threshold=0.3)

print(f"\n信頼度閾値: 0.3")
print("フレーム別の検出結果:\n")

total_car = 0
total_bicycle = 0
all_detections = []

for frame_idx in test_frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret:
        continue
    
    # フレームをテンソルに変換
    frame_tensor = preprocess_frame(frame)
    
    # 推論
    result = detector.predict(frame_tensor)
    
    # 検出結果を分析
    car_count = sum(1 for label in result['labels'] if label == 'car')
    bicycle_count = sum(1 for label in result['labels'] if label == 'bicycle')
    total_count = len(result['labels'])
    
    print(f"フレーム {frame_idx}: 総検出数={total_count}, 車={car_count}, 自転車={bicycle_count}")
    
    # スコアの詳細
    if result['labels']:
        car_scores = [s for label, s in zip(result['labels'], result['scores']) if label == 'car']
        bicycle_scores = [s for label, s in zip(result['labels'], result['scores']) if label == 'bicycle']
        
        if car_scores:
            print(f"  車のスコア: min={min(car_scores):.3f}, max={max(car_scores):.3f}, 平均={sum(car_scores)/len(car_scores):.3f}")
        if bicycle_scores:
            print(f"  自転車のスコア: min={min(bicycle_scores):.3f}, max={max(bicycle_scores):.3f}, 平均={sum(bicycle_scores)/len(bicycle_scores):.3f}")
        
        # その他のクラスがあるか
        other_labels = set(result['labels']) - {'car', 'bicycle'}
        if other_labels:
            for label in other_labels:
                count = sum(1 for l in result['labels'] if l == label)
                print(f"  {label}: {count}個")
    
    total_car += car_count
    total_bicycle += bicycle_count
    all_detections.extend([(frame_idx, label, score) for label, score in zip(result['labels'], result['scores'])])

cap.release()

print(f"\n【統計情報】")
print(f"テストフレーム合計: 車={total_car}, 自転車={total_bicycle}")

# 信頼度別の分析
if all_detections:
    print(f"\n【スコア分布】")
    car_detections = [d for d in all_detections if d[1] == 'car']
    bicycle_detections = [d for d in all_detections if d[1] == 'bicycle']
    
    if car_detections:
        scores = [d[2] for d in car_detections]
        print(f"車: {len(scores)}個")
        print(f"  スコア範囲: {min(scores):.3f} - {max(scores):.3f}")
        print(f"  平均: {sum(scores)/len(scores):.3f}")
        print(f"  0.3-0.5: {sum(1 for s in scores if 0.3 <= s < 0.5)}個")
        print(f"  0.5-0.7: {sum(1 for s in scores if 0.5 <= s < 0.7)}個")
        print(f"  0.7-0.9: {sum(1 for s in scores if 0.7 <= s < 0.9)}個")
        print(f"  0.9-1.0: {sum(1 for s in scores if 0.9 <= s <= 1.0)}個")
    
    if bicycle_detections:
        scores = [d[2] for d in bicycle_detections]
        print(f"自転車: {len(scores)}個")
        print(f"  スコア範囲: {min(scores):.3f} - {max(scores):.3f}")
        print(f"  平均: {sum(scores)/len(scores):.3f}")
    else:
        print(f"自転車: 検出なし")

print("\n" + "="*80)
print("【結論】")
print("="*80)

if total_bicycle == 0:
    print("⚠ 自転車が検出されていません")
    print("\n考えられる原因:")
    print("1. 動画に自転車が映っていない")
    print("2. YOLOモデルの精度不足")
    print("3. 自転車が小さい、または遠い")
    print("4. 信頼度閾値が高すぎる")
    print("\n推奨:")
    print("- 信頼度閾値をさらに下げてテスト（例：0.1）")
    print("- 動画の内容を確認")
else:
    print(f"✓ 車={total_car}個、自転車={total_bicycle}個が検出されました")

print("="*80)
