"""
結果可視化モジュール
"""

import matplotlib
matplotlib.use('Agg')  # GUI環境なしでも動作するように
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List
import os


# スタイル設定
sns.set_style("whitegrid")
plt.rcParams['font.sans-serif'] = ['Yu Gothic', 'Meiryo', 'MS Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ResultVisualizer:
    """結果可視化クラス"""
    
    def __init__(self, output_dir: str = 'output'):
        """
        初期化
        
        Args:
            output_dir: 出力ディレクトリ
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_detection_counts(self, counts_df: pd.DataFrame, save_path: str = None) -> plt.Figure:
        """
        検知数の棒グラフを作成
        
        Args:
            counts_df: 検知数データフレーム
            save_path: 保存パス（Noneの場合は保存しない）
            
        Returns:
            Figureオブジェクト
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        models = counts_df['model']
        x = np.arange(len(models))
        width = 0.35
        
        ax.bar(x - width/2, counts_df['car_count'], width, label='車', color='#2ecc71')
        ax.bar(x + width/2, counts_df['bicycle_count'], width, label='自転車', color='#3498db')
        
        ax.set_xlabel('モデル', fontsize=12)
        ax.set_ylabel('検知数', fontsize=12)
        ax.set_title('モデル別検知数比較', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_processing_times(self, times_df: pd.DataFrame, save_path: str = None) -> plt.Figure:
        """
        処理時間の棒グラフを作成
        
        Args:
            times_df: 処理時間データフレーム
            save_path: 保存パス
            
        Returns:
            Figureオブジェクト
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # 平均処理時間
        models = times_df['model']
        mean_times = times_df['mean_time']
        
        bars1 = ax1.bar(models, mean_times, color='#e74c3c')
        ax1.set_xlabel('モデル', fontsize=12)
        ax1.set_ylabel('平均処理時間 (秒)', fontsize=12)
        ax1.set_title('フレーム当たり平均処理時間', fontsize=14, fontweight='bold')
        ax1.tick_params(axis='x', rotation=15)
        ax1.grid(True, alpha=0.3)
        
        # 値をバーの上に表示
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}s',
                    ha='center', va='bottom', fontsize=9)
        
        # 総処理時間
        total_times = times_df['total_time']
        
        bars2 = ax2.bar(models, total_times, color='#9b59b6')
        ax2.set_xlabel('モデル', fontsize=12)
        ax2.set_ylabel('総処理時間 (秒)', fontsize=12)
        ax2.set_title('総処理時間', fontsize=14, fontweight='bold')
        ax2.tick_params(axis='x', rotation=15)
        ax2.grid(True, alpha=0.3)
        
        # 値をバーの上に表示
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}s',
                    ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_bbox_height_comparison(self, height_stats_df: pd.DataFrame, 
                                    save_path: str = None) -> plt.Figure:
        """
        BBOX高さ（Y軸長さ）の比較ボックスプロット
        
        Args:
            height_stats_df: BBOX高さ統計データフレーム
            save_path: 保存パス
            
        Returns:
            Figureオブジェクト
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # 車のBBOX高さ
        car_data = height_stats_df[height_stats_df['class'] == 'car']
        if not car_data.empty:
            models_car = car_data['model']
            means_car = car_data['mean']
            stds_car = car_data['std']
            
            ax1.bar(models_car, means_car, yerr=stds_car, capsize=5, color='#2ecc71', alpha=0.7)
            ax1.set_xlabel('モデル', fontsize=12)
            ax1.set_ylabel('BBOX高さ (ピクセル)', fontsize=12)
            ax1.set_title('車のBBOX高さ比較', fontsize=14, fontweight='bold')
            ax1.tick_params(axis='x', rotation=15)
            ax1.grid(True, alpha=0.3)
        
        # 自転車のBBOX高さ
        bicycle_data = height_stats_df[height_stats_df['class'] == 'bicycle']
        if not bicycle_data.empty:
            models_bike = bicycle_data['model']
            means_bike = bicycle_data['mean']
            stds_bike = bicycle_data['std']
            
            ax2.bar(models_bike, means_bike, yerr=stds_bike, capsize=5, color='#3498db', alpha=0.7)
            ax2.set_xlabel('モデル', fontsize=12)
            ax2.set_ylabel('BBOX高さ (ピクセル)', fontsize=12)
            ax2.set_title('自転車のBBOX高さ比較', fontsize=14, fontweight='bold')
            ax2.tick_params(axis='x', rotation=15)
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_bbox_area_comparison(self, area_stats_df: pd.DataFrame, 
                                  save_path: str = None) -> plt.Figure:
        """
        BBOXサイズ（面積）の比較グラフ
        
        Args:
            area_stats_df: BBOX面積統計データフレーム
            save_path: 保存パス
            
        Returns:
            Figureオブジェクト
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # 車のBBOX面積
        car_data = area_stats_df[area_stats_df['class'] == 'car']
        if not car_data.empty:
            models_car = car_data['model']
            means_car = car_data['mean']
            stds_car = car_data['std']
            
            ax1.bar(models_car, means_car, yerr=stds_car, capsize=5, color='#2ecc71', alpha=0.7)
            ax1.set_xlabel('モデル', fontsize=12)
            ax1.set_ylabel('BBOX面積 (ピクセル²)', fontsize=12)
            ax1.set_title('車のBBOXサイズ比較', fontsize=14, fontweight='bold')
            ax1.tick_params(axis='x', rotation=15)
            ax1.grid(True, alpha=0.3)
        
        # 自転車のBBOX面積
        bicycle_data = area_stats_df[area_stats_df['class'] == 'bicycle']
        if not bicycle_data.empty:
            models_bike = bicycle_data['model']
            means_bike = bicycle_data['mean']
            stds_bike = bicycle_data['std']
            
            ax2.bar(models_bike, means_bike, yerr=stds_bike, capsize=5, color='#3498db', alpha=0.7)
            ax2.set_xlabel('モデル', fontsize=12)
            ax2.set_ylabel('BBOX面積 (ピクセル²)', fontsize=12)
            ax2.set_title('自転車のBBOXサイズ比較', fontsize=14, fontweight='bold')
            ax2.tick_params(axis='x', rotation=15)
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def create_all_plots(self, summary_report: Dict[str, pd.DataFrame], 
                        prefix: str = 'comparison') -> Dict[str, str]:
        """
        全てのグラフを作成して保存
        
        Args:
            summary_report: サマリーレポート辞書
            prefix: ファイル名のプレフィックス
            
        Returns:
            保存されたファイルパスの辞書
        """
        saved_files = {}
        
        print(f"[グラフ生成] サマリーレポートのキー: {summary_report.keys()}")
        
        # 検知数グラフ
        if 'detection_counts' in summary_report:
            df = summary_report['detection_counts']
            print(f"[グラフ生成] detection_counts: {len(df) if df is not None else 0} 行")
            if df is not None and not df.empty:
                try:
                    path = os.path.join(self.output_dir, f'{prefix}_detection_counts.png')
                    self.plot_detection_counts(df, path)
                    saved_files['detection_counts'] = path
                    print(f"[グラフ生成] 検知数グラフを保存: {path}")
                    plt.close()
                except Exception as e:
                    print(f"[グラフ生成エラー] 検知数グラフ: {e}")
        
        # 処理時間グラフ
        if 'processing_times' in summary_report:
            df = summary_report['processing_times']
            print(f"[グラフ生成] processing_times: {len(df) if df is not None else 0} 行")
            if df is not None and not df.empty:
                try:
                    path = os.path.join(self.output_dir, f'{prefix}_processing_times.png')
                    self.plot_processing_times(df, path)
                    saved_files['processing_times'] = path
                    print(f"[グラフ生成] 処理時間グラフを保存: {path}")
                    plt.close()
                except Exception as e:
                    print(f"[グラフ生成エラー] 処理時間グラフ: {e}")
        
        # BBOX高さグラフ
        if 'bbox_height_stats' in summary_report:
            df = summary_report['bbox_height_stats']
            print(f"[グラフ生成] bbox_height_stats: {len(df) if df is not None else 0} 行")
            if df is not None and not df.empty:
                try:
                    path = os.path.join(self.output_dir, f'{prefix}_bbox_heights.png')
                    self.plot_bbox_height_comparison(df, path)
                    saved_files['bbox_heights'] = path
                    print(f"[グラフ生成] BBOX高さグラフを保存: {path}")
                    plt.close()
                except Exception as e:
                    print(f"[グラフ生成エラー] BBOX高さグラフ: {e}")
        
        # BBOX面積グラフ
        if 'bbox_area_stats' in summary_report:
            df = summary_report['bbox_area_stats']
            print(f"[グラフ生成] bbox_area_stats: {len(df) if df is not None else 0} 行")
            if df is not None and not df.empty:
                try:
                    path = os.path.join(self.output_dir, f'{prefix}_bbox_areas.png')
                    self.plot_bbox_area_comparison(df, path)
                    saved_files['bbox_areas'] = path
                    print(f"[グラフ生成] BBOX面積グラフを保存: {path}")
                    plt.close()
                except Exception as e:
                    print(f"[グラフ生成エラー] BBOX面積グラフ: {e}")
        
        print(f"[グラフ生成] 合計 {len(saved_files)} 個のグラフを保存しました")
        return saved_files


if __name__ == "__main__":
    # テスト
    visualizer = ResultVisualizer()
    print("Visualizerのテストが完了しました")
