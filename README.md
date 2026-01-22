# 物体検出モデル比較システム

複数の物体検出モデル（SSD, Faster R-CNN, RetinaNet, DETR, RT-DETR）を使用して、車と自転車の検知性能を比較するGUIアプリケーションです。

## 機能

- 5つの物体検出モデルによる検知性能比較
- 車・自転車の検知数比較
- BBOX高さ（Y軸長さ）の統計分析
- BBOXサイズ（面積）の統計分析
- 処理時間の比較
- 結果のグラフ化とCSV出力

## セットアップ

### 1. 仮想環境の作成とパッケージインストール

```bash
# Windowsの場合
setup_env.bat
```

または手動でセットアップ:

```bash
# 仮想環境作成
python -m venv venv

# 仮想環境有効化（Windows）
venv\Scripts\activate

# パッケージインストール
pip install -r requirements.txt
```

### 2. アプリケーションの起動

```bash
python main_gui.py
```

## 使い方

1. **動画ファイル選択**: 「動画を選択」ボタンをクリックして、検出対象の動画ファイルを選択します

2. **モデル選択**: 比較したいモデルにチェックを入れます（複数選択可）

3. **処理オプション設定**:
   - フレームスキップ間隔: 処理するフレームの間隔（1=全フレーム処理）
   - 最大処理フレーム数: 処理するフレームの上限（0=制限なし）

4. **検出実行**: 「検出実行」ボタンをクリックして処理を開始します

5. **結果確認**: 処理ログに検知数と処理時間の結果が表示されます

6. **エクスポート**: 「結果をエクスポート」ボタンで、グラフとCSVファイルを出力します

## 出力ファイル

結果は`output/`ディレクトリに保存されます：

### グラフ（PNG形式）
- `comparison_*_detection_counts.png` - モデル別検知数比較
- `comparison_*_processing_times.png` - 処理時間比較
- `comparison_*_bbox_heights.png` - BBOX高さ比較
- `comparison_*_bbox_areas.png` - BBOXサイズ比較

### CSVファイル
- `comparison_detection_counts_*.csv` - 検知数データ
- `comparison_bbox_height_stats_*.csv` - BBOX高さ統計
- `comparison_bbox_area_stats_*.csv` - BBOXサイズ統計
- `comparison_processing_times_*.csv` - 処理時間データ
- `comparison_all_detections_*.csv` - 全検出結果の詳細データ

## 使用モデル

1. **SSD300 VGG16** - 高速な検出モデル
2. **Faster R-CNN ResNet50 FPN** - 高精度な2段階検出モデル
3. **RetinaNet ResNet50 FPN** - EfficientDetの代替モデル
4. **DETR ResNet50** - Transformerベースの検出モデル
5. **RT-DETR ResNet50** - リアルタイムDETR

すべてのモデルは事前学習済み（COCOデータセット）を使用します。

## システム要件

- Python 3.8以上
- GPU推奨（CUDA対応）、CPUでも動作可能
- メモリ: 8GB以上推奨

## トラブルシューティング

### モデルのロードに失敗する場合
- インターネット接続を確認してください（初回実行時にモデルをダウンロードします）
- メモリ不足の場合は、処理するモデル数を減らしてください

### 処理が遅い場合
- フレームスキップ間隔を大きくしてください
- 最大処理フレーム数を制限してください
- GPUが利用可能か確認してください

## ライセンス

本プロジェクトで使用しているモデルは、それぞれのライセンスに従います。
