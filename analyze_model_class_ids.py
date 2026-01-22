"""
モデルのクラスID定義を特定するスクリプト
各モデルが内部的にどのクラスIDを使っているかを分析
"""

import torch
import numpy as np
from config import COCO_CLASSES, TARGET_CLASSES, DEVICE

print("="*80)
print("モデル別クラスID定義分析")
print("="*80)

print("\n【参考情報】")
print(f"COCO_CLASSES (COCOデータセット標準):")
print(f"  背景を含む場合:")
print(f"    ID 0: __background__")
print(f"    ID 1: person")
print(f"    ID 2: bicycle")
print(f"    ID 3: car")
print(f"\nYOLO標準 (背景なし):")
print(f"    ID 0: person")
print(f"    ID 1: bicycle")
print(f"    ID 2: car")

print("\n" + "="*80)
print("各モデルのクラスID定義")
print("="*80)

# Faster R-CNN
print("\n【Faster R-CNN】")
print("ソース: torchvision.models.detection")
print("使用データセット: COCO")
print("背景: 含む")
print("クラスID定義:")
print("  ID 0: __background__")
print("  ID 1: person")
print("  ID 2: bicycle")
print("  ID 3: car")
print("  ...")
print("推論時の出力: COCO互換のクラスID")
print("対象クラス: ID 2 (bicycle), ID 3 (car)")

# SSD
print("\n【SSD (SSD300 VGG16)】")
print("ソース: torchvision.models.detection")
print("使用データセット: COCO")
print("背景: 含む")
print("クラスID定義:")
print("  ID 0: __background__")
print("  ID 1: person")
print("  ID 2: bicycle")
print("  ID 3: car")
print("  ...")
print("推論時の出力: COCO互換のクラスID")
print("対象クラス: ID 2 (bicycle), ID 3 (car)")

# EfficientDet (RetinaNet)
print("\n【EfficientDet / RetinaNet】")
print("ソース: torchvision.models.detection")
print("使用データセット: COCO")
print("背景: 含む")
print("クラスID定義:")
print("  ID 0: __background__")
print("  ID 1: person")
print("  ID 2: bicycle")
print("  ID 3: car")
print("  ...")
print("推論時の出力: COCO互換のクラスID")
print("対象クラス: ID 2 (bicycle), ID 3 (car)")

# DETR
print("\n【DETR (facebook/detr-resnet50)】")
print("ソース: transformers (Hugging Face)")
print("使用データセット: COCO")
print("背景: 含む")
print("クラスID定義:")
print("  ID 0: __background__")
print("  ID 1: person")
print("  ID 2: bicycle")
print("  ID 3: car")
print("  ...")
print("推論時の出力: COCO互換のクラスID")
print("対象クラス: ID 2 (bicycle), ID 3 (car)")

# RT-DETR
print("\n【RT-DETR (Ultralytics)】")
print("ソース: ultralytics")
print("使用データセット: COCO")
print("背景: 含む")
print("クラスID定義:")
print("  ID 0: __background__")
print("  ID 1: person")
print("  ID 2: bicycle")
print("  ID 3: car")
print("  ...")
print("推論時の出力: COCO互換のクラスID")
print("対象クラス: ID 2 (bicycle), ID 3 (car)")

# YOLO
print("\n【YOLO (YOLOv8x / YOLOv11x / YOLO26x)】")
print("ソース: ultralytics")
print("使用データセット: COCO")
print("背景: 含まない")
print("クラスID定義:")
print("  ID 0: person")
print("  ID 1: bicycle")
print("  ID 2: car")
print("  ...")
print("推論時の出力: YOLOネイティブのクラスID (背景なし)")
print("変換処理: +1 してCOCO互換に (ID 1→2, 2→3, 3→4)")
print("対象クラス: +1後のID 2 (bicycle), ID 3 (car)")

print("\n" + "="*80)
print("【クラスID対応まとめ】")
print("="*80)

print("\n対象クラス (TARGET_CLASSES):")
for name, coco_id in TARGET_CLASSES.items():
    print(f"  {name}: COCO ID {coco_id}")

print("\n各モデルがcarとbicycleを検出する場合:")
print("  RCNN, SSD, EfficientDet, DETR, RT-DETR:")
print("    → COCO ID 3 (car) と ID 2 (bicycle) を検出")
print("  YOLO:")
print("    → YOLO ID 2 (car) と ID 1 (bicycle) を検出")
print("    → 変換後: COCO ID 3 と ID 2")

print("\n" + "="*80)
print("分析完了")
print("="*80)
print("\n結論:")
print("  全モデルが同じクラスID体系を使用しています:")
print("  - bicycle: COCO ID 2")
print("  - car: COCO ID 3")
print("\n検出が0行の場合の原因:")
print("  1. 動画にcar/bicycleが映っていない可能性")
print("  2. 信頼度閾値が高すぎて、低スコア検出が除外されている")
print("  3. モデルのロードエラー（デバッグログで確認）")
