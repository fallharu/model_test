"""
物体検出モデル比較GUIアプリケーション（改良版）
- 詳細なエラーハンドリング
- グラフ・データ出力時のエラー報告
- より堅牢な処理フロー
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import os
from datetime import datetime
import traceback

# モデルとプロセッサのインポート
from model_ssd import SSDDetector
from model_rcnn import FasterRCNNDetector
from model_efficientdet import EfficientDetDetector
from model_detr import DETRDetector
from model_rtdetr import RTDETRDetector
from model_yolo import YOLODetector
from video_processor import VideoProcessor
from visualizer import ResultVisualizer
from exporter import ResultExporter
from config import DEVICE


class ModelDetectionGUI:
    """改良版物体検出モデル比較GUIアプリケーション"""
    
    def __init__(self, root):
        """
        初期化
        
        Args:
            root: tkinterルートウィンドウ
        """
        self.root = root
        self.root.title(f"物体検出モデル比較システム (Device: {DEVICE.upper()})")
        self.root.geometry("1000x800")
        self.root.resizable(True, True)
        
        self.video_path = None
        self.processing = False
        self.results = None
        
        # 利用可能なモデル
        self.available_models = {
            'Faster R-CNN': lambda **kwargs: FasterRCNNDetector(**kwargs),
            'SSD300': lambda **kwargs: SSDDetector(**kwargs),
            'RetinaNet (EfficientDet代替)': lambda **kwargs: EfficientDetDetector(**kwargs),
            'DETR': lambda **kwargs: DETRDetector(**kwargs),
            'RT-DETR': lambda **kwargs: RTDETRDetector(**kwargs),
            'YOLOv8x': lambda **kwargs: YOLODetector(variant='yolov8x', **kwargs),
            'YOLOv11x': lambda **kwargs: YOLODetector(variant='yolov11x', **kwargs),
            'YOLOv26x': lambda **kwargs: YOLODetector(variant='yolo26x', **kwargs),
        }
        
        self.setup_ui()
    
    def setup_ui(self):
        """UIをセットアップ"""
        # メインコンテナ
        main_container = ttk.Frame(self.root, padding="10")
        main_container.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 左パネル（設定）
        left_panel = ttk.Frame(main_container)
        left_panel.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 5))
        
        # 右パネル（ログ）
        right_panel = ttk.Frame(main_container)
        right_panel.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(5, 0))
        
        # グリッドの重み設定
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_container.columnconfigure(0, weight=0)
        main_container.columnconfigure(1, weight=1)
        main_container.rowconfigure(0, weight=1)
        
        # ===== 左パネルの設定 =====
        
        # 動画選択セクション
        file_frame = ttk.LabelFrame(left_panel, text="動画ファイル選択", padding="10")
        file_frame.pack(fill=tk.X, pady=5)
        
        self.file_label = ttk.Label(file_frame, text="ファイル: 未選択", foreground="gray")
        self.file_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        ttk.Button(file_frame, text="参照", command=self.select_video, width=8).pack(side=tk.RIGHT, padx=5)
        
        # モデル選択セクション
        model_frame = ttk.LabelFrame(left_panel, text="モデル選択（複数選択可）", padding="10")
        model_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # スクロール可能にするためのキャンバスを使用
        canvas = tk.Canvas(model_frame, highlightthickness=0)
        scrollbar = ttk.Scrollbar(model_frame, orient=tk.VERTICAL, command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        self.model_vars = {}
        for model_name in self.available_models.keys():
            var = tk.BooleanVar(value=False)
            self.model_vars[model_name] = var
            ttk.Checkbutton(scrollable_frame, text=model_name, variable=var).pack(anchor=tk.W, padx=5, pady=2)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # 処理オプション
        options_frame = ttk.LabelFrame(left_panel, text="処理オプション", padding="10")
        options_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(options_frame, text="フレームスキップ:").grid(row=0, column=0, sticky=tk.W)
        self.skip_frames_var = tk.IntVar(value=5)
        ttk.Spinbox(options_frame, from_=1, to=30, textvariable=self.skip_frames_var, width=10).grid(row=0, column=1, padx=5)
        
        ttk.Label(options_frame, text="最大フレーム数:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.max_frames_var = tk.IntVar(value=300)
        ttk.Spinbox(options_frame, from_=10, to=10000, textvariable=self.max_frames_var, width=10).grid(row=1, column=1, padx=5)
        
        # ボタンセクション
        button_frame = ttk.Frame(left_panel)
        button_frame.pack(fill=tk.X, pady=10)
        
        self.run_button = ttk.Button(button_frame, text="検出実行", command=self.run_detection)
        self.run_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        self.export_button = ttk.Button(button_frame, text="結果をエクスポート", command=self.export_results, state=tk.DISABLED)
        self.export_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        # ステータス
        status_frame = ttk.Frame(left_panel)
        status_frame.pack(fill=tk.X, pady=5)
        
        self.status_label = ttk.Label(status_frame, text="待機中", foreground="blue")
        self.status_label.pack(anchor=tk.W)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(status_frame, variable=self.progress_var, maximum=100, length=300)
        self.progress_bar.pack(fill=tk.X, pady=5)
        
        # ===== 右パネルのログ =====
        
        log_frame = ttk.LabelFrame(right_panel, text="処理ログ", padding="10")
        log_frame.pack(fill=tk.BOTH, expand=True)
        
        self.log_text = scrolledtext.ScrolledText(log_frame, height=40, width=60, wrap=tk.WORD)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        
        # ログのタグ設定
        self.log_text.tag_configure("info", foreground="black")
        self.log_text.tag_configure("success", foreground="green")
        self.log_text.tag_configure("warning", foreground="orange")
        self.log_text.tag_configure("error", foreground="red")
    
    def log(self, message, tag="info"):
        """ログを追加"""
        self.log_text.insert(tk.END, message + "\n", tag)
        self.log_text.see(tk.END)
        self.root.update_idletasks()
    
    def select_video(self):
        """動画ファイルを選択"""
        filepath = filedialog.askopenfilename(
            title="動画ファイルを選択",
            filetypes=[
                ("動画ファイル", "*.mp4 *.avi *.mov *.mkv *.flv *.wmv"),
                ("すべてのファイル", "*.*")
            ]
        )
        
        if filepath:
            self.video_path = filepath
            filename = os.path.basename(filepath)
            self.file_label.config(text=f"ファイル: {filename}", foreground="black")
            self.log(f"動画ファイルを選択: {filename}", "info")
    
    def run_detection(self):
        """検出を実行"""
        if not self.video_path:
            messagebox.showerror("エラー", "動画ファイルを選択してください")
            return
        
        selected_models = [name for name, var in self.model_vars.items() if var.get()]
        if not selected_models:
            messagebox.showerror("エラー", "少なくとも1つのモデルを選択してください")
            return
        
        if self.processing:
            messagebox.showwarning("警告", "処理中です。しばらくお待ちください")
            return
        
        # 別スレッドで処理を実行
        thread = threading.Thread(target=self._process_video, args=(selected_models,))
        thread.daemon = True
        thread.start()
    
    def _process_video(self, selected_models):
        """動画処理のワーカースレッド"""
        try:
            self.processing = True
            self.run_button.config(state='disabled')
            self.export_button.config(state='disabled')
            self.progress_var.set(0)
            self.log_text.delete(1.0, tk.END)
            
            self.log("\n" + "="*60, "info")
            self.log("【検出処理を開始】", "info")
            self.log(f"使用デバイス: {DEVICE}", "info")
            self.log(f"選択モデル: {', '.join(selected_models)}", "info")
            self.log("="*60, "info")
            
            # VideoProcessorを作成
            processor = VideoProcessor(self.video_path)
            
            # モデルをロード
            self.log("\n【モデルのロード】", "info")
            for model_name in selected_models:
                self.update_status(f"{model_name}をロード中...")
                self.log(f"  {model_name}...", "info")
                
                try:
                    detector_factory = self.available_models[model_name]
                    detector = detector_factory(device=DEVICE)
                    processor.add_detector(model_name, detector)
                    self.log(f"    ✓ ロード完了", "success")
                except Exception as e:
                    error_msg = f"    ✗ ロード失敗: {str(e)}"
                    self.log(error_msg, "error")
                    self.log(traceback.format_exc(), "error")
                    continue
            
            # 処理オプション取得
            skip_frames = self.skip_frames_var.get()
            max_frames = self.max_frames_var.get()
            if max_frames == 0:
                max_frames = None
            
            self.log("\n【動画処理】", "info")
            self.update_status("動画を処理中...")
            
            # 動画処理
            try:
                results = processor.process_video(
                    skip_frames=skip_frames,
                    max_frames=max_frames,
                    progress_callback=self.update_progress
                )
                self.results = results
            except Exception as e:
                self.log(f"\n✗ 動画処理に失敗しました: {str(e)}", "error")
                self.log(traceback.format_exc(), "error")
                raise
            
            # 結果を表示
            self.log("\n" + "-"*60, "info")
            self.log("【処理完了】", "success")
            self.log(f"処理フレーム数: {results['processed_frames']}", "info")
            
            # データの検証
            summary_report = results['summary_report']
            self.log("\n【検出結果の分析】", "info")
            
            # 検知数
            counts_df = summary_report.get('detection_counts')
            if counts_df is not None and not counts_df.empty:
                self.log("  検知数:", "info")
                for _, row in counts_df.iterrows():
                    self.log(f"    {row['model']}: 車={row['car_count']}, 自転車={row['bicycle_count']}", "info")
            else:
                self.log("  ⚠ 検出されたオブジェクトがありません", "warning")
            
            # 処理時間
            times_df = summary_report.get('processing_times')
            if times_df is not None and not times_df.empty:
                self.log("  処理時間:", "info")
                for _, row in times_df.iterrows():
                    self.log(f"    {row['model']}: 平均={row['mean_time']:.3f}秒", "info")
            
            self.update_status("完了")
            self.progress_var.set(100)
            self.export_button.config(state='normal')
            
            messagebox.showinfo("完了", "検出処理が完了しました！\n結果をエクスポートできます。")
            
        except Exception as e:
            self.log(f"\n✗ エラーが発生: {str(e)}", "error")
            self.log(traceback.format_exc(), "error")
            messagebox.showerror("エラー", f"処理中にエラーが発生しました:\n{str(e)}")
        
        finally:
            self.processing = False
            self.run_button.config(state='normal')
    
    def export_results(self):
        """結果をエクスポート"""
        if not self.results:
            messagebox.showwarning("警告", "エクスポートする結果がありません")
            return
        
        try:
            self.log("\n" + "="*60, "info")
            self.log("【エクスポート処理】", "info")
            self.log("="*60, "info")
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            prefix = f"comparison_{timestamp}"
            summary_report = self.results['summary_report']
            
            # グラフ生成
            self.log("\n【グラフを生成中】", "info")
            visualizer = ResultVisualizer(output_dir='output')
            graph_files = {}
            
            try:
                graph_files = visualizer.create_all_plots(summary_report, prefix)
                if graph_files:
                    self.log(f"  ✓ {len(graph_files)} 個のグラフを生成", "success")
                    for graph_type, path in graph_files.items():
                        self.log(f"    - {graph_type}: {os.path.basename(path)}", "info")
                else:
                    self.log("  ⚠ グラフが生成されませんでした（データがない可能性）", "warning")
            except Exception as e:
                self.log(f"  ✗ グラフ生成エラー: {str(e)}", "error")
                self.log(traceback.format_exc(), "error")
            
            # CSV出力
            self.log("\n【CSVファイルを生成中】", "info")
            exporter = ResultExporter(output_dir='output')
            csv_files = {}
            
            try:
                csv_files = exporter.export_all(summary_report, prefix)
                if csv_files:
                    self.log(f"  ✓ {len(csv_files)} 個のCSVファイルを生成", "success")
                    for csv_type, path in csv_files.items():
                        self.log(f"    - {csv_type}: {os.path.basename(path)}", "info")
                else:
                    self.log("  ⚠ CSVファイルが生成されませんでした", "warning")
            except Exception as e:
                self.log(f"  ✗ CSV出力エラー: {str(e)}", "error")
                self.log(traceback.format_exc(), "error")
            
            # サマリー
            self.log("\n【エクスポート完了】", "success")
            self.log(f"保存先: output/", "info")
            
            if not graph_files and not csv_files:
                messagebox.showwarning(
                    "警告",
                    "グラフとCSVファイルが生成されませんでした。\n"
                    "検出データがない可能性があります。\n"
                    "ログを確認してください。"
                )
            else:
                messagebox.showinfo(
                    "完了",
                    f"エクスポートが完了しました！\n\n"
                    f"グラフ: {len(graph_files)}個\n"
                    f"CSV: {len(csv_files)}個\n\n"
                    f"保存先: output/"
                )
                
                # outputフォルダを開く
                if messagebox.askyesno("確認", "出力フォルダを開きますか？"):
                    os.startfile('output')
        
        except Exception as e:
            self.log(f"\n✗ エクスポート処理中にエラー: {str(e)}", "error")
            self.log(traceback.format_exc(), "error")
            messagebox.showerror("エラー", f"エクスポート中にエラーが発生しました:\n{str(e)}")
    
    def update_status(self, status):
        """ステータスを更新"""
        self.status_label.config(text=status)
        self.root.update_idletasks()
    
    def update_progress(self, current, total):
        """進捗を更新"""
        if total > 0:
            progress = (current / total) * 100
            self.progress_var.set(progress)
            self.update_status(f"処理中... {current}/{total} フレーム")
            self.root.update_idletasks()


def main():
    """メイン関数"""
    root = tk.Tk()
    app = ModelDetectionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
