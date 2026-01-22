"""
物体検出モデル比較GUIアプリケーション
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import os
from datetime import datetime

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


class DetectionComparisonGUI:
    """物体検出モデル比較GUIアプリケーション"""
    
    def __init__(self, root):
        """
        初期化
        
        Args:
            root: tkinterルートウィンドウ
        """
        self.root = root
        self.root.title(f"物体検出モデル比較システム (Device: {DEVICE.upper()})")
        self.root.geometry("950x750")
        
        self.video_path = None
        self.processing = False
        self.results = None
        
        # 利用可能なモデル
        self.available_models = {
            'SSD300': lambda **kwargs: SSDDetector(**kwargs),
            'Faster R-CNN': lambda **kwargs: FasterRCNNDetector(**kwargs),
            'RetinaNet (EfficientDet代替)': lambda **kwargs: EfficientDetDetector(**kwargs),
            'DETR': lambda **kwargs: DETRDetector(**kwargs),
            'RT-DETR': lambda **kwargs: RTDETRDetector(**kwargs),
            'YOLOv8x': lambda **kwargs: YOLODetector(variant='yolov8x', **kwargs),
            'YOLOv11x': lambda **kwargs: YOLODetector(variant='yolov11x', **kwargs),
            'YOLOv26x': lambda **kwargs: YOLODetector(variant='yolo26x', **kwargs),
        }
        
        self.selected_models = {}
        
        self.setup_ui()
    
    def setup_ui(self):
        """UIをセットアップ"""
        # メインフレーム
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 動画選択セクション
        file_frame = ttk.LabelFrame(main_frame, text="動画ファイル選択", padding="10")
        file_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        self.file_label = ttk.Label(file_frame, text="ファイル: 未選択", foreground="gray")
        self.file_label.grid(row=0, column=0, sticky=tk.W, padx=5)
        
        ttk.Button(file_frame, text="動画を選択", command=self.select_video).grid(
            row=0, column=1, padx=5
        )
        
        # モデル選択セクション
        model_frame = ttk.LabelFrame(main_frame, text="モデル選択（複数選択可）", padding="10")
        model_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        self.model_vars = {}
        for idx, model_name in enumerate(self.available_models.keys()):
            var = tk.BooleanVar(value=True)
            self.model_vars[model_name] = var
            ttk.Checkbutton(model_frame, text=model_name, variable=var).grid(
                row=idx, column=0, sticky=tk.W, padx=5, pady=2
            )
        
        # 処理オプション
        options_frame = ttk.LabelFrame(main_frame, text="処理オプション", padding="10")
        options_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Label(options_frame, text="フレームスキップ間隔:").grid(row=0, column=0, sticky=tk.W, padx=5)
        self.skip_frames_var = tk.IntVar(value=5)
        ttk.Spinbox(options_frame, from_=1, to=30, textvariable=self.skip_frames_var, width=10).grid(
            row=0, column=1, padx=5
        )
        ttk.Label(options_frame, text="(1=全フレーム処理)").grid(row=0, column=2, sticky=tk.W)
        
        ttk.Label(options_frame, text="最大処理フレーム数:").grid(row=1, column=0, sticky=tk.W, padx=5)
        self.max_frames_var = tk.IntVar(value=300)
        ttk.Spinbox(options_frame, from_=10, to=10000, textvariable=self.max_frames_var, width=10).grid(
            row=1, column=1, padx=5
        )
        ttk.Label(options_frame, text="(0=制限なし)").grid(row=1, column=2, sticky=tk.W)
        
        # 実行ボタン
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=2, pady=10)
        
        self.run_button = ttk.Button(button_frame, text="検出実行", command=self.run_detection, 
                                     style='Accent.TButton')
        self.run_button.grid(row=0, column=0, padx=5)
        
        ttk.Button(button_frame, text="結果をエクスポート", command=self.export_results).grid(
            row=0, column=1, padx=5
        )
        
        # 進捗表示
        progress_frame = ttk.LabelFrame(main_frame, text="進捗状況", padding="10")
        progress_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, 
                                           maximum=100, length=760)
        self.progress_bar.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=5)
        
        self.status_label = ttk.Label(progress_frame, text="待機中...")
        self.status_label.grid(row=1, column=0, sticky=tk.W)
        
        # ログ表示
        log_frame = ttk.LabelFrame(main_frame, text="処理ログ", padding="10")
        log_frame.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        
        self.log_text = scrolledtext.ScrolledText(log_frame, height=15, width=100)
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # グリッドの重み設定
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(5, weight=1)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
    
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
            self.log(f"動画ファイルを選択: {filename}")
    
    def run_detection(self):
        """検出を実行"""
        if not self.video_path:
            messagebox.showerror("エラー", "動画ファイルを選択してください")
            return
        
        # 選択されたモデルを確認
        selected = [name for name, var in self.model_vars.items() if var.get()]
        if not selected:
            messagebox.showerror("エラー", "少なくとも1つのモデルを選択してください")
            return
        
        if self.processing:
            messagebox.showwarning("警告", "処理中です。しばらくお待ちください")
            return
        
        # 別スレッドで処理を実行
        thread = threading.Thread(target=self._process_video, args=(selected,))
        thread.daemon = True
        thread.start()
    
    def _process_video(self, selected_models):
        """動画処理のワーカースレッド"""
        try:
            self.processing = True
            self.run_button.config(state='disabled')
            self.progress_var.set(0)
            
            self.log("\n" + "="*80)
            self.log("検出処理を開始...")
            self.log(f"使用デバイス: {DEVICE}")
            self.log(f"選択モデル: {', '.join(selected_models)}")
            
            # VideoProcessorを作成
            processor = VideoProcessor(self.video_path)
            
            # モデルをロード
            for model_name in selected_models:
                self.update_status(f"{model_name}をロード中...")
                self.log(f"[{model_name}] ロード中...")
                
                detector_factory = self.available_models[model_name]
                detector = detector_factory(device=DEVICE)
                processor.add_detector(model_name, detector)
                
                self.log(f"[{model_name}] ロード完了")
            
            # 処理オプション取得
            skip_frames = self.skip_frames_var.get()
            max_frames = self.max_frames_var.get()
            if max_frames == 0:
                max_frames = None
            
            self.update_status("動画を処理中...")
            
            # 動画処理
            results = processor.process_video(
                skip_frames=skip_frames,
                max_frames=max_frames,
                progress_callback=self.update_progress
            )
            
            self.results = results
            
            # 結果を表示
            self.log("\n" + "-"*80)
            self.log("処理完了！")
            self.log(f"処理フレーム数: {results['processed_frames']}")
            
            # 検知数
            counts_df = results['summary_report']['detection_counts']
            self.log("\n【検知数】")
            for _, row in counts_df.iterrows():
                self.log(f"  {row['model']}: 車={row['car_count']}, 自転車={row['bicycle_count']}")
            
            # 処理時間
            times_df = results['summary_report']['processing_times']
            self.log("\n【処理時間】")
            for _, row in times_df.iterrows():
                self.log(f"  {row['model']}: 平均={row['mean_time']:.3f}秒, 合計={row['total_time']:.1f}秒")
            
            self.update_status("完了")
            self.progress_var.set(100)
            
            messagebox.showinfo("完了", "検出処理が完了しました！\n結果をエクスポートできます。")
            
        except Exception as e:
            self.log(f"\n[エラー] 処理中にエラーが発生: {str(e)}")
            import traceback
            self.log(traceback.format_exc())
            messagebox.showerror("エラー", f"処理中にエラーが発生しました:\n{str(e)}")
        
        finally:
            self.processing = False
            self.run_button.config(state='normal')
    
    def export_results(self):
        """結果をエクスポート"""
        if not self.results:
            messagebox.showwarning("警告", "エクスポートする結果がありません。\n先に検出を実行してください。")
            return
        
        try:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            prefix = f"comparison_{timestamp}"
            
            # 可視化
            self.log("\nグラフを生成中...")
            self.log(f"サマリーレポートキー: {list(self.results['summary_report'].keys())}")
            visualizer = ResultVisualizer(output_dir='output')
            graph_files = visualizer.create_all_plots(self.results['summary_report'], prefix)
            
            self.log(f"生成されたグラフファイル数: {len(graph_files)}")
            for graph_type, path in graph_files.items():
                self.log(f"  グラフ保存: {graph_type} -> {path}")
            
            if len(graph_files) == 0:
                self.log("警告: グラフが生成されませんでした")
            
            # CSVエクスポート
            self.log("\nCSVファイルを生成中...")
            exporter = ResultExporter(output_dir='output')
            csv_files = exporter.export_all(self.results['summary_report'], prefix)
            
            self.log(f"生成されたCSVファイル数: {len(csv_files)}")
            for csv_type, path in csv_files.items():
                self.log(f"  CSV保存: {csv_type} -> {path}")
            
            self.log("\nエクスポート完了！")
            
            messagebox.showinfo("完了", 
                              f"エクスポートが完了しました！\n\n"
                              f"保存先: output/\n"
                              f"グラフ: {len(graph_files)}個\n"
                              f"CSV: {len(csv_files)}個")
            
            # outputフォルダを開く
            if messagebox.askyesno("確認", "出力フォルダを開きますか？"):
                os.startfile('output')
        
        except Exception as e:
            self.log(f"\n[エラー] エクスポート中にエラー: {str(e)}")
            import traceback
            self.log(traceback.format_exc())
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
    
    def log(self, message):
        """ログを追加"""
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.root.update_idletasks()


def main():
    """メイン関数"""
    root = tk.Tk()
    app = DetectionComparisonGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
