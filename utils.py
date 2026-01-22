"""
共通ユーティリティ関数
"""

import cv2
import numpy as np
from PIL import Image
import torch
from typing import Tuple, Dict, Any


def get_video_info(video_path: str) -> Dict[str, Any]:
    """
    動画ファイルの情報を取得
    
    Args:
        video_path: 動画ファイルパス
        
    Returns:
        動画情報の辞書（fps, total_frames, width, height, duration）
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"動画ファイルを開けません: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0
    
    cap.release()
    
    return {
        'fps': fps,
        'total_frames': total_frames,
        'width': width,
        'height': height,
        'duration': duration
    }


def read_video_frame(video_path: str, frame_idx: int) -> np.ndarray:
    """
    動画から特定のフレームを読み込む
    
    Args:
        video_path: 動画ファイルパス
        frame_idx: フレームインデックス
        
    Returns:
        フレーム画像（BGR形式）
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        raise ValueError(f"フレーム {frame_idx} の読み込みに失敗しました")
    
    return frame


def preprocess_frame(frame: np.ndarray, target_size: Tuple[int, int] = None) -> torch.Tensor:
    """
    フレームを前処理してテンソルに変換
    
    Args:
        frame: 入力フレーム（BGR形式）
        target_size: リサイズ後のサイズ（width, height）、Noneの場合はリサイズなし
        
    Returns:
        前処理済みテンソル [C, H, W]
    """
    # BGR to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # リサイズ
    if target_size is not None:
        frame_rgb = cv2.resize(frame_rgb, target_size)
    
    # numpy to PIL
    pil_image = Image.fromarray(frame_rgb)
    
    # PIL to tensor [C, H, W]
    tensor = torch.from_numpy(np.array(pil_image)).permute(2, 0, 1).float() / 255.0
    
    return tensor


def draw_bboxes(frame: np.ndarray, bboxes: list, labels: list, scores: list) -> np.ndarray:
    """
    フレームにBBOXを描画
    
    Args:
        frame: 入力フレーム（BGR形式）
        bboxes: BBOX座標のリスト [[x1, y1, x2, y2], ...]
        labels: ラベルのリスト
        scores: スコアのリスト
        
    Returns:
        BBOX描画済みフレーム
    """
    output = frame.copy()
    
    # クラスごとの色設定
    colors = {
        'car': (0, 255, 0),      # 緑
        'bicycle': (255, 0, 0)   # 青
    }
    
    for bbox, label, score in zip(bboxes, labels, scores):
        x1, y1, x2, y2 = map(int, bbox)
        color = colors.get(label, (0, 255, 255))
        
        # BBOX描画
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        
        # ラベルとスコア描画
        text = f"{label}: {score:.2f}"
        cv2.putText(output, text, (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return output


def standardize_detection_result(boxes: torch.Tensor, labels: torch.Tensor, 
                                 scores: torch.Tensor, class_names: list,
                                 target_classes: dict) -> Dict[str, list]:
    """
    検出結果を標準フォーマットに変換
    
    Args:
        boxes: BBOX座標テンソル [N, 4] (x1, y1, x2, y2)
        labels: ラベルテンソル [N]
        scores: スコアテンソル [N]
        class_names: クラス名リスト
        target_classes: 対象クラス辞書 {'car': 3, 'bicycle': 2}
        
    Returns:
        標準化された検出結果
    """
    result = {
        'bboxes': [],
        'labels': [],
        'scores': [],
        'bbox_heights': [],
        'bbox_areas': []
    }
    
    # 対象クラスIDのセット
    target_class_ids = set(target_classes.values())
    
    # デバッグ: 対象クラスの表示（最初のみ）
    if not hasattr(standardize_detection_result, '_debug_printed'):
        print(f"\n[CONFIG] 対象クラスID: {target_class_ids}")
        print(f"[CONFIG] 対象クラス設定: {target_classes}")
        print(f"[CONFIG] COCO_CLASSES: {class_names[:10]}...")  # 最初の10個のみ表示
        standardize_detection_result._debug_printed = True
    
    detected_classes = {}
    filtered_count = 0
    
    for i in range(len(boxes)):
        label_id = int(labels[i])
        
        # 検出されたクラスをカウント
        if label_id not in detected_classes:
            detected_classes[label_id] = 0
        detected_classes[label_id] += 1
        
        # 対象クラスのみフィルタリング
        if label_id not in target_class_ids:
            filtered_count += 1
            continue
        
        # クラス名を取得
        try:
            class_name = class_names[label_id]
        except IndexError:
            class_name = f"Unknown(ID:{label_id})"
        
        # BBOX情報を抽出
        bbox = boxes[i].tolist()
        x1, y1, x2, y2 = bbox
        height = y2 - y1
        area = (x2 - x1) * (y2 - y1)
        
        result['bboxes'].append(bbox)
        result['labels'].append(class_name)
        result['scores'].append(float(scores[i]))
        result['bbox_heights'].append(height)
        result['bbox_areas'].append(area)
    
    # デバッグ: フィルタリング結果（検出がある場合のみ）
    if len(labels) > 0:
        print(f"[DETECT] 検出数: {len(labels)}, クラス別: {detected_classes}, 対象外除外: {filtered_count}, 記録: {len(result['labels'])}")
    
    return result


def calculate_bbox_stats(bbox_heights: list, bbox_areas: list) -> Dict[str, float]:
    """
    BBOXの統計情報を計算
    
    Args:
        bbox_heights: BBOX高さのリスト
        bbox_areas: BBOX面積のリスト
        
    Returns:
        統計情報の辞書
    """
    if not bbox_heights:
        return {
            'height_mean': 0.0,
            'height_median': 0.0,
            'height_std': 0.0,
            'area_mean': 0.0,
            'area_median': 0.0,
            'area_std': 0.0
        }
    
    return {
        'height_mean': float(np.mean(bbox_heights)),
        'height_median': float(np.median(bbox_heights)),
        'height_std': float(np.std(bbox_heights)),
        'area_mean': float(np.mean(bbox_areas)),
        'area_median': float(np.median(bbox_areas)),
        'area_std': float(np.std(bbox_areas))
    }
