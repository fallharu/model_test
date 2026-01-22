"""
クラスID検証スクリプト
各モデルが何を検出しているか、どのクラスIDが使われているかを確認
"""

import torch
import cv2
import numpy as np
from config import COCO_CLASSES, TARGET_CLASSES, DEVICE

print("="*80)
print("クラスID検証")
print("="*80)

print("\n【設定情報】")
print(f"使用デバイス: {DEVICE}")
print(f"\n対象クラス設定 (TARGET_CLASSES):")
for class_name, class_id in TARGET_CLASSES.items():
    print(f"  {class_name}: ID {class_id}")

print(f"\nCOCO_CLASSES (全クラス):")
for idx, class_name in enumerate(COCO_CLASSES[:10]):
    print(f"  ID {idx}: {class_name}")
print("  ...")

print(f"\n対象クラスのCOCOでの位置:")
for class_name, class_id in TARGET_CLASSES.items():
    coco_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else "不正"
    print(f"  ID {class_id}: {coco_name} (対象: {class_name})")

# テスト画像を作成（パス内の動画から１フレーム取得）
print("\n【モデルテスト】")
print("サンプル画像で各モデルをテストします...\n")

# ダミー画像を作成
test_image_np = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
test_image_tensor = torch.from_numpy(test_image_np).permute(2, 0, 1).float() / 255.0

models_to_test = [
    ('Faster R-CNN', 'model_rcnn', 'FasterRCNNDetector'),
    ('SSD', 'model_ssd', 'SSDDetector'),
    ('EfficientDet', 'model_efficientdet', 'EfficientDetDetector'),
    ('DETR', 'model_detr', 'DETRDetector'),
    ('RT-DETR', 'model_rtdetr', 'RTDETRDetector'),
    ('YOLOv8x', 'model_yolo', 'YOLODetector'),
]

def get_class_id_from_name(class_name):
    """クラス名からクラスIDを検索"""
    try:
        return COCO_CLASSES.index(class_name)
    except ValueError:
        return "不明"

for display_name, module_name, class_name in models_to_test:
    try:
        print(f"\n{'='*60}")
        print(f"テスト中: {display_name}")
        print(f"{'='*60}")
        
        # 動的インポート
        module = __import__(module_name)
        DetectorClass = getattr(module, class_name)
        
        # モデルを初期化
        if display_name.startswith('YOLO'):
            variant = display_name.replace('YOLO', 'yolo').lower()
            detector = DetectorClass(variant=variant, device=DEVICE, confidence_threshold=0.3)
        else:
            detector = DetectorClass(device=DEVICE, confidence_threshold=0.3)
        
        # 検出を実行
        result = detector.predict(test_image_tensor)
        
        print(f"\n検出結果:")
        print(f"  検出数: {len(result['labels'])}")
        
        if result['labels']:
            print(f"\n  詳細:")
            for i, (label_name, score) in enumerate(zip(result['labels'], result['scores'])):
                class_id = get_class_id_from_name(label_name)
                is_target = class_id in TARGET_CLASSES.values()
                target_mark = "✓ 対象" if is_target else "✗ 対象外"
                print(f"    [{i+1}] ID {class_id}: {label_name} (スコア: {score:.3f}) {target_mark}")
        else:
            print(f"  (検出なし)")
        
    except Exception as e:
        print(f"エラー: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "="*80)
print("テスト完了")
print("="*80)
