"""
改良版物体検出モデル比較システム GUI
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import queue
from typing import List
from video_processor import VideoProcessor
from video_generator import VideoGenerator
from analyzer import DetectionAnalyzer
from exporter import ResultExporter
from visualizer import ResultVisualizer
from config import VIDEO_CONFIG, MODEL_CONFIG
from PIL import Image, ImageTk

class ImprovedDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("物体検出モデル性能比較システム (改良版)")
        self.root.geometry("1000x800")
        self.processor = None
        self.results = None
        self.video_path = ""
        self._setup_ui()
        self.queue = queue.Queue()
        self.root.after(100, self._process_queue)

    def _setup_ui(self):
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        pane = ttk.PanedWindow(main_frame, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True)
        self.left_panel = ttk.Frame(pane, width=300)
        self.right_panel = ttk.Frame(pane)
        pane.add(self.left_panel, weight=1)
        pane.add(self.right_panel, weight=3)
        self._setup_left_panel(self.left_panel)
        self._setup_right_panel(self.right_panel)

    def _setup_left_panel(self, parent):
        file_frame = ttk.LabelFrame(parent, text="動画ファイル", padding=5)
        file_frame.pack(fill=tk.X, padx=5, pady=5)
        self.file_label = ttk.Label(file_frame, text="ファイルが選択されていません", wraplength=250)
        self.file_label.pack(pady=5)
        ttk.Button(file_frame, text="動画を選択", command=self.select_video).pack(fill=tk.X)
        model_frame = ttk.LabelFrame(parent, text="モデル選択", padding=5)
        model_frame.pack(fill=tk.X, padx=5, pady=5)
        self.model_vars = {}
        for m_id, config in MODEL_CONFIG.items():
            var = tk.BooleanVar(value=True)
            self.model_vars[m_id] = var
            ttk.Checkbutton(model_frame, text=config['name'], variable=var).pack(anchor=tk.W)
        self.run_button = ttk.Button(parent, text="検出を実行", command=self.run_detection, state=tk.DISABLED)
        self.run_button.pack(fill=tk.X, padx=5, pady=10)
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(parent, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, padx=5, pady=5)
        self.status_label = ttk.Label(parent, text="待機中")
        self.status_label.pack(pady=5)
        log_frame = ttk.LabelFrame(parent, text="ログ", padding=5)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.log_text = tk.Text(log_frame, height=10, width=30)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        export_frame = ttk.LabelFrame(parent, text="出力オプション", padding=5)
        export_frame.pack(fill=tk.X, padx=5, pady=5)
        self.export_button = ttk.Button(export_frame, text="結果をエクスポート", command=self.export_results, state=tk.DISABLED)
        self.export_button.pack(fill=tk.X, pady=2)
        legend_frame = ttk.Frame(export_frame)
        legend_frame.pack(fill=tk.X, pady=2)
        ttk.Label(legend_frame, text="凡例位置:").pack(side=tk.LEFT)
        self.legend_position_var = tk.StringVar(value="top-right")
        legend_options = [("右上", "top-right"), ("右下", "bottom-right"), ("左上", "top-left"), ("左下", "bottom-left")]
        self.legend_map = {opt[0]: opt[1] for opt in legend_options}
        self.legend_dropdown = ttk.Combobox(legend_frame, textvariable=self.legend_position_var, values=[o[0] for o in legend_options], state="readonly", width=12)
        self.legend_dropdown.pack(side=tk.LEFT, padx=5)
        self.video_button = ttk.Button(export_frame, text="BBOX付き動画を生成", command=self.generate_video, state=tk.DISABLED)
        self.video_button.pack(fill=tk.X, pady=2)

    def _setup_right_panel(self, parent):
        self.tabs = ttk.Notebook(parent)
        self.tabs.pack(fill=tk.BOTH, expand=True)
        self.tab_counts = ttk.Frame(self.tabs)
        self.tab_times = ttk.Frame(self.tabs)
        self.tab_heights = ttk.Frame(self.tabs)
        self.tab_areas = ttk.Frame(self.tabs)
        self.tabs.add(self.tab_counts, text="検知数")
        self.tabs.add(self.tab_times, text="処理時間")
        self.tabs.add(self.tab_heights, text="BBOX高さ")
        self.tabs.add(self.tab_areas, text="BBOX面積")
        self.img_labels = {}
        for tab in [self.tab_counts, self.tab_times, self.tab_heights, self.tab_areas]:
            label = ttk.Label(tab)
            label.pack(fill=tk.BOTH, expand=True)
            self.img_labels[tab] = label

    def select_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov")])
        if path:
            self.video_path = path
            self.file_label.config(text=os.path.basename(path))
            self.run_button.config(state=tk.NORMAL)

    def log(self, msg): self.queue.put(("log", msg))
    def update_status(self, msg, color="black"): self.queue.put(("status", (msg, color)))

    def run_detection(self):
        selected_models = [m for m, var in self.model_vars.items() if var.get()]
        if not selected_models:
            messagebox.showwarning("警告", "モデルを選択してください")
            return
        self.run_button.config(state=tk.DISABLED)
        self.export_button.config(state=tk.DISABLED)
        self.video_button.config(state=tk.DISABLED)
        threading.Thread(target=self._detection_thread, args=(selected_models,), daemon=True).start()

    def _detection_thread(self, models):
        try:
            self.log("処理開始...")
            from config import DEVICE
            
            # VideoProcessorを作成
            processor = VideoProcessor(self.video_path)
            
            # モデルをロード
            model_instances = {}
            for model_name in models:
                self.log(f"[{model_name}] ロード中...")
                # モデルの動的ロード
                if model_name == 'SSD300':
                    from model_ssd import SSDDetector
                    detector = SSDDetector(device=DEVICE)
                elif model_name == 'Faster R-CNN':
                    from model_rcnn import FasterRCNNDetector
                    detector = FasterRCNNDetector(device=DEVICE)
                elif model_name == 'RetinaNet (EfficientDet代替)':
                    from model_efficientdet import EfficientDetDetector
                    detector = EfficientDetDetector(device=DEVICE)
                elif model_name == 'DETR':
                    from model_detr import DETRDetector
                    detector = DETRDetector(device=DEVICE)
                elif model_name == 'RT-DETR':
                    from model_rtdetr import RTDETRDetector
                    detector = RTDETRDetector(device=DEVICE)
                elif 'YOLO' in model_name:
                    from model_yolo import YOLODetector
                    variant = model_name.split('v')[-1].lower()
                    detector = YOLODetector(variant=f'yolo{variant}', device=DEVICE)
                else:
                    continue
                
                processor.add_detector(model_name, detector)
                self.log(f"[{model_name}] ロード完了")
            
            # 動画処理
            def progress_callback(current, total):
                progress = (current / total) * 100 if total > 0 else 0
                self.queue.put(("progress", progress))
            
            self.results = processor.process_video(
                skip_frames=1,
                max_frames=None,
                progress_callback=progress_callback
            )
            self.queue.put(("complete", None))
        except Exception as e:
            import traceback
            self.log(f"エラー: {e}")
            self.log(traceback.format_exc())
            self.update_status(f"エラー発生", "red")
            self.queue.put(("error", str(e)))

    def _process_queue(self):
        try:
            while True:
                msg_type, data = self.queue.get_nowait()
                if msg_type == "log":
                    self.log_text.insert(tk.END, data + "\n")
                    self.log_text.see(tk.END)
                elif msg_type == "status":
                    self.status_label.config(text=data[0], foreground=data[1])
                elif msg_type == "progress":
                    self.progress_var.set(data)
                elif msg_type == "complete":
                    self._on_completion()
                elif msg_type == "error":
                    self.run_button.config(state=tk.NORMAL)
        except queue.Empty: pass
        self.root.after(100, self._process_queue)

    def _on_completion(self):
        self.log("分析中...")
        visualizer = ResultVisualizer()
        saved_plots = visualizer.create_all_plots(self.results['summary_report'])
        self._display_plots(saved_plots)
        self.run_button.config(state=tk.NORMAL)
        self.export_button.config(state=tk.NORMAL)
        self.video_button.config(state=tk.NORMAL)
        self.update_status("完了", "green")
        messagebox.showinfo("完了", "すべてのモデルの処理が完了しました")

    def _display_plots(self, plots):
        tab_map = {'detection_counts': self.tab_counts, 'processing_times': self.tab_times, 'bbox_heights': self.tab_heights, 'bbox_areas': self.tab_areas}
        for key, tab in tab_map.items():
            if key in plots:
                img = Image.open(plots[key]).resize((700, 450))
                photo = ImageTk.PhotoImage(img)
                self.img_labels[tab].config(image=photo)
                self.img_labels[tab].image = photo

    def export_results(self):
        if not self.results: return
        exporter = ResultExporter()
        files = exporter.export_all(self.results['summary_report'])
        self.log(f"エクスポート完了: {len(files)}ファイル")
        messagebox.showinfo("完了", f"CSVファイルをoutputディレクトリに出力しました。")

    def generate_video(self):
        if not self.results: return
        self.video_button.config(state=tk.DISABLED)
        threading.Thread(target=self._video_thread, daemon=True).start()

    def _video_thread(self):
        try:
            self.log("動画生成中...")
            gen = VideoGenerator()
            pos = self.legend_map.get(self.legend_position_var.get(), "top-right")
            out = gen.create_annotated_video(self.video_path, self.results['summary_report']['all_detections'], legend_position=pos, progress_callback=lambda c, t: self.progress_var.set((c/t)*100))
            self.log(f"動画生成完了: {out}")
            self.queue.put(("status", ("動画生成完了", "green")))
            self.queue.put(("video_complete", out))
        except Exception as e:
            self.log(f"動画エラー: {e}")
        finally: self.root.after(0, lambda: self.video_button.config(state=tk.NORMAL))

if __name__ == "__main__":
    root = tk.Tk()
    app = ImprovedDetectionGUI(root)
    root.mainloop()
