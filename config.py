"""
物体検出モデル比較システムの設定ファイル
"""

import torch

# デバイス設定
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 検出対象クラス（COCOデータセット）
# bicycle: 2, car: 3
TARGET_CLASSES = {
    'car': 3,
    'bicycle': 2
}

# COCOクラス名
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# モデル設定
MODEL_CONFIG = {
    'ssd': {
        'name': 'SSD300',
        'input_size': 300,
        'confidence_threshold': 0.5
    },
    'rcnn': {
        'name': 'Faster R-CNN ResNet50 FPN',
        'input_size': None,  # 可変
        'confidence_threshold': 0.5
    },
    'efficientdet': {
        'name': 'EfficientDet-D0',
        'input_size': 512,
        'confidence_threshold': 0.5
    },
    'detr': {
        'name': 'DETR ResNet50',
        'input_size': 800,
        'confidence_threshold': 0.7,
        'model_id': 'facebook/detr-resnet50'
    },
    'rtdetr': {
        'name': 'RT-DETR ResNet50',
        'input_size': 640,
        'confidence_threshold': 0.5,
        'weights': 'models/rtdetr-l.pt'
    },
    'yolov8x': {
        'name': 'YOLOv8x',
        'input_size': 640,
        'confidence_threshold': 0.5,
        'weights': 'models/yolov8x.pt'
    },
    'yolov11x': {
        'name': 'YOLOv11x',
        'input_size': 640,
        'confidence_threshold': 0.5,
        'weights': 'models/yolov11x.pt'
    },
    'yolo26x': {
        'name': 'YOLO26x',
        'input_size': 640,
        'confidence_threshold': 0.5,
        'weights': 'models/yolo26x.pt'
    }
}

# 動画処理設定
VIDEO_CONFIG = {
    'skip_frames': 1,  # フレームスキップ（1=すべてのフレームを処理）
    'max_frames': None,  # 最大処理フレーム数（None=全フレーム）
    'output_dir': 'output'  # 出力ディレクトリ
}

# 可視化設定
VIS_CONFIG = {
    'figsize': (15, 10),
    'dpi': 100,
    'style': 'seaborn-v0_8-darkgrid'
}

# CSV出力設定
CSV_CONFIG = {
    'output_dir': 'output',
    'encoding': 'utf-8-sig'  # Excel互換のためBOM付きUTF-8
}
