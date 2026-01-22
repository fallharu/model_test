"""
CSV出力機能
"""

import pandas as pd
import os
from datetime import datetime
from typing import Dict


class ResultExporter:
    """結果エクスポートクラス"""
    
    def __init__(self, output_dir: str = 'output'):
        """
        初期化
        
        Args:
            output_dir: 出力ディレクトリ
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def export_detection_counts(self, counts_df: pd.DataFrame, prefix: str = 'comparison') -> str:
        """
        検知数をCSVに出力
        
        Args:
            counts_df: 検知数データフレーム
            prefix: ファイル名のプレフィックス
            
        Returns:
            保存されたファイルパス
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{prefix}_detection_counts_{timestamp}.csv'
        filepath = os.path.join(self.output_dir, filename)
        
        # 列名を日本語に変更
        counts_df_jp = counts_df.copy()
        counts_df_jp.columns = ['モデル', '車検知数', '自転車検知数', '合計検知数']
        
        counts_df_jp.to_csv(filepath, index=False, encoding='utf-8-sig')
        return filepath
    
    def export_bbox_height_stats(self, height_stats_df: pd.DataFrame, 
                                 prefix: str = 'comparison') -> str:
        """
        BBOX高さ統計をCSVに出力
        
        Args:
            height_stats_df: BBOX高さ統計データフレーム
            prefix: ファイル名のプレフィックス
            
        Returns:
            保存されたファイルパス
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{prefix}_bbox_height_stats_{timestamp}.csv'
        filepath = os.path.join(self.output_dir, filename)
        
        # 列名を日本語に変更
        stats_df_jp = height_stats_df.copy()
        stats_df_jp.columns = ['モデル', 'クラス', '平均', '中央値', '標準偏差', '最小', '最大', '検知数']
        
        # クラス名を日本語に
        stats_df_jp['クラス'] = stats_df_jp['クラス'].replace({'car': '車', 'bicycle': '自転車'})
        
        stats_df_jp.to_csv(filepath, index=False, encoding='utf-8-sig')
        return filepath
    
    def export_bbox_area_stats(self, area_stats_df: pd.DataFrame, 
                               prefix: str = 'comparison') -> str:
        """
        BBOX面積統計をCSVに出力
        
        Args:
            area_stats_df: BBOX面積統計データフレーム
            prefix: ファイル名のプレフィックス
            
        Returns:
            保存されたファイルパス
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{prefix}_bbox_area_stats_{timestamp}.csv'
        filepath = os.path.join(self.output_dir, filename)
        
        # 列名を日本語に変更
        stats_df_jp = area_stats_df.copy()
        stats_df_jp.columns = ['モデル', 'クラス', '平均', '中央値', '標準偏差', '最小', '最大', '検知数']
        
        # クラス名を日本語に
        stats_df_jp['クラス'] = stats_df_jp['クラス'].replace({'car': '車', 'bicycle': '自転車'})
        
        stats_df_jp.to_csv(filepath, index=False, encoding='utf-8-sig')
        return filepath
    
    def export_processing_times(self, times_df: pd.DataFrame, 
                               prefix: str = 'comparison') -> str:
        """
        処理時間をCSVに出力
        
        Args:
            times_df: 処理時間データフレーム
            prefix: ファイル名のプレフィックス
            
        Returns:
            保存されたファイルパス
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{prefix}_processing_times_{timestamp}.csv'
        filepath = os.path.join(self.output_dir, filename)
        
        # 列名を日本語に変更
        times_df_jp = times_df.copy()
        times_df_jp.columns = ['モデル', '平均処理時間(秒)', '中央値処理時間(秒)', 
                               '標準偏差(秒)', '総処理時間(秒)', 'フレーム数']
        
        times_df_jp.to_csv(filepath, index=False, encoding='utf-8-sig')
        return filepath
    
    def export_all_detections(self, all_detections_df: pd.DataFrame, 
                             prefix: str = 'comparison') -> str:
        """
        全検出結果をCSVに出力
        
        Args:
            all_detections_df: 全検出結果データフレーム
            prefix: ファイル名のプレフィックス
            
        Returns:
            保存されたファイルパス
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{prefix}_all_detections_{timestamp}.csv'
        filepath = os.path.join(self.output_dir, filename)
        
        # 列名を日本語に変更
        detections_df_jp = all_detections_df.copy()
        detections_df_jp.columns = ['モデル', 'フレーム番号', 'クラス', 'X1', 'Y1', 'X2', 'Y2', 
                                     'スコア', 'BBOX高さ', 'BBOX面積']
        
        # クラス名を日本語に
        detections_df_jp['クラス'] = detections_df_jp['クラス'].replace({'car': '車', 'bicycle': '自転車'})
        
        detections_df_jp.to_csv(filepath, index=False, encoding='utf-8-sig')
        return filepath
    
    def export_detection_frame_stats(self, frame_stats_df: pd.DataFrame, 
                                     prefix: str = 'comparison') -> str:
        """
        検知フレーム数統計をCSVに出力
        
        Args:
            frame_stats_df: 検知フレーム数統計データフレーム
            prefix: ファイル名のプレフィックス
            
        Returns:
            保存されたファイルパス
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{prefix}_detection_frame_stats_{timestamp}.csv'
        filepath = os.path.join(self.output_dir, filename)
        
        # 列名を日本語に変更
        stats_df_jp = frame_stats_df.copy()
        stats_df_jp.columns = ['モデル', '総フレーム数', '検知フレーム数', '検知率(%)']
        
        stats_df_jp.to_csv(filepath, index=False, encoding='utf-8-sig')
        return filepath
    
    def export_frame_detection_timeline(self, timeline_df: pd.DataFrame, 
                                        prefix: str = 'comparison') -> str:
        """
        フレーム検知タイムラインをCSVに出力
        
        Args:
            timeline_df: フレーム検知タイムラインデータフレーム
            prefix: ファイル名のプレフィックス
            
        Returns:
            保存されたファイルパス
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{prefix}_frame_detection_timeline_{timestamp}.csv'
        filepath = os.path.join(self.output_dir, filename)
        
        # 列名を日本語に変更
        timeline_df_jp = timeline_df.copy()
        timeline_df_jp.rename(columns={'frame_idx': 'フレーム番号'}, inplace=True)
        
        # True/Falseを○/×に変換
        for col in timeline_df_jp.columns:
            if col != 'フレーム番号':
                timeline_df_jp[col] = timeline_df_jp[col].apply(lambda x: '○' if x else '×')
        
        timeline_df_jp.to_csv(filepath, index=False, encoding='utf-8-sig')
        return filepath
    
    def export_detection_count_timeline(self, count_timeline_df: pd.DataFrame, 
                                        prefix: str = 'comparison') -> str:
        """
        検知数時系列をCSVに出力
        
        Args:
            count_timeline_df: 検知数時系列データフレーム
            prefix: ファイル名のプレフィックス
            
        Returns:
            保存されたファイルパス
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{prefix}_detection_count_timeline_{timestamp}.csv'
        filepath = os.path.join(self.output_dir, filename)
        
        # 列名を日本語に変更
        timeline_df_jp = count_timeline_df.copy()
        timeline_df_jp.columns = ['フレーム番号', 'モデル', '車検知数', '自転車検知数', '合計検知数']
        
        timeline_df_jp.to_csv(filepath, index=False, encoding='utf-8-sig')
        return filepath
    
    def export_confidence_timeline(self, confidence_timeline_df: pd.DataFrame, 
                                   prefix: str = 'comparison') -> str:
        """
        検知信頼度時系列をCSVに出力
        
        Args:
            confidence_timeline_df: 検知信頼度時系列データフレーム
            prefix: ファイル名のプレフィックス
            
        Returns:
            保存されたファイルパス
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{prefix}_confidence_timeline_{timestamp}.csv'
        filepath = os.path.join(self.output_dir, filename)
        
        # 列名を日本語に変更
        timeline_df_jp = confidence_timeline_df.copy()
        timeline_df_jp.columns = ['フレーム番号', 'モデル', '平均信頼度']
        
        timeline_df_jp.to_csv(filepath, index=False, encoding='utf-8-sig')
        return filepath
    
    def export_confidence_stats(self, confidence_stats_df: pd.DataFrame, 
                                prefix: str = 'comparison') -> str:
        """
        検知信頼度統計をCSVに出力
        
        Args:
            confidence_stats_df: 検知信頼度統計データフレーム
            prefix: ファイル名のプレフィックス
            
        Returns:
            保存されたファイルパス
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{prefix}_confidence_stats_{timestamp}.csv'
        filepath = os.path.join(self.output_dir, filename)
        
        # 列名を日本語に変更
        stats_df_jp = confidence_stats_df.copy()
        stats_df_jp.columns = ['モデル', 'クラス', '平均', '中央値', '標準偏差', '最小', '最大', '検知数']
        
        # クラス名を日本語に
        stats_df_jp['クラス'] = stats_df_jp['クラス'].replace({'car': '車', 'bicycle': '自転車'})
        
        stats_df_jp.to_csv(filepath, index=False, encoding='utf-8-sig')
        return filepath
    
    def export_all(self, summary_report: Dict[str, pd.DataFrame], 
                   prefix: str = 'comparison') -> Dict[str, str]:
        """
        全てのデータをCSVに出力
        
        Args:
            summary_report: サマリーレポート辞書
            prefix: ファイル名のプレフィックス
            
        Returns:
            保存されたファイルパスの辞書
        """
        saved_files = {}
        
        if 'detection_counts' in summary_report and not summary_report['detection_counts'].empty:
            path = self.export_detection_counts(summary_report['detection_counts'], prefix)
            saved_files['detection_counts'] = path
        
        if 'bbox_height_stats' in summary_report and not summary_report['bbox_height_stats'].empty:
            path = self.export_bbox_height_stats(summary_report['bbox_height_stats'], prefix)
            saved_files['bbox_height_stats'] = path
        
        if 'bbox_area_stats' in summary_report and not summary_report['bbox_area_stats'].empty:
            path = self.export_bbox_area_stats(summary_report['bbox_area_stats'], prefix)
            saved_files['bbox_area_stats'] = path
        
        if 'processing_times' in summary_report and not summary_report['processing_times'].empty:
            path = self.export_processing_times(summary_report['processing_times'], prefix)
            saved_files['processing_times'] = path
        
        if 'all_detections' in summary_report and not summary_report['all_detections'].empty:
            path = self.export_all_detections(summary_report['all_detections'], prefix)
            saved_files['all_detections'] = path
        
        if 'detection_frame_stats' in summary_report and not summary_report['detection_frame_stats'].empty:
            path = self.export_detection_frame_stats(summary_report['detection_frame_stats'], prefix)
            saved_files['detection_frame_stats'] = path
        
        if 'frame_detection_timeline' in summary_report and not summary_report['frame_detection_timeline'].empty:
            path = self.export_frame_detection_timeline(summary_report['frame_detection_timeline'], prefix)
            saved_files['frame_detection_timeline'] = path
        
        if 'detection_count_timeline' in summary_report and not summary_report['detection_count_timeline'].empty:
            path = self.export_detection_count_timeline(summary_report['detection_count_timeline'], prefix)
            saved_files['detection_count_timeline'] = path
        
        if 'confidence_timeline' in summary_report and not summary_report['confidence_timeline'].empty:
            path = self.export_confidence_timeline(summary_report['confidence_timeline'], prefix)
            saved_files['confidence_timeline'] = path
        
        if 'confidence_stats' in summary_report and not summary_report['confidence_stats'].empty:
            path = self.export_confidence_stats(summary_report['confidence_stats'], prefix)
            saved_files['confidence_stats'] = path
        
        return saved_files


if __name__ == "__main__":
    # テスト
    exporter = ResultExporter()
    print("Exporterのテストが完了しました")
