"""
组长的统一画图与评估模块，生成报告用的高清图表，输出到 assets/。

运行：python -m src.evaluate

1. 成绩对比柱状图（读取 outputs/metrics/strategy_metrics.csv）
2. 净值与回撤曲线（目前只有 Buy & Hold 与双均线两条基准）
3. 预测 vs 真实收盘价（读取 outputs/preds/ 四份预测）
4. 特征相关性热力图（只用 2025-10-10 及之前的训练期数据）
5. 双均线买卖点标注图
另输出 assets/metrics_summary.csv 成绩汇总表。
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec

# Set English font and styling
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 180
plt.rcParams['savefig.dpi'] = 180
plt.rcParams['figure.figsize'] = (12, 7)

warnings.filterwarnings('ignore')


class ProjectEvaluator:
    """Project Evaluator and Visualization Class"""

    def __init__(self, project_root: Path):
        """
        Initialize evaluator

        Args:
            project_root: Project root directory path
        """
        self.root = Path(project_root)
        self.output_dir = self.root / "assets"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Define color scheme
        self.colors = {
            'ridge': '#2E86AB',
            'lightgbm': '#A23B72',
            'tqnet': '#F18F01',
            'patchtst': '#C73E1D',
            'buy_hold': '#6C757D',
            'dual_ma': '#28A745'
        }

        # Define model display names
        self.model_names = {
            'ridge': 'Ridge',
            'lightgbm': 'LightGBM',
            'tqnet': 'TQNet',
            'patchtst': 'PatchTST',
            'buy_hold': 'Buy & Hold',
            'dual_ma': 'Dual MA'
        }

        print(f"Evaluator initialized, output directory: {self.output_dir}")

    def load_predictions(self) -> Dict[str, pd.DataFrame]:
        """Load all model prediction results"""
        preds_dir = self.root / "outputs" / "preds"
        predictions = {}

        model_files = {
            'ridge': 'ridge_predictions.csv',
            'lightgbm': 'lightgbm_predictions.csv',
            'tqnet': 'tqnet_predictions.csv',
            'patchtst': 'patchtst_predictions.csv'
        }

        for model, filename in model_files.items():
            file_path = preds_dir / filename
            if file_path.exists():
                df = pd.read_csv(file_path, encoding='utf-8-sig')
                df['date'] = pd.to_datetime(df['date'])
                predictions[model] = df
                print(f"✓ Loaded {model} predictions: {len(df)} rows")
            else:
                print(f"✗ Not found {model} prediction file: {file_path}")

        return predictions

    def load_baselines(self) -> Dict[str, pd.DataFrame]:
        """Load baseline strategy backtest results"""
        tables_dir = self.root / "outputs" / "tables"
        baselines = {}

        baseline_files = {
            'buy_hold': 'buy_hold_equity.csv',
            'dual_ma': 'dual_ma_equity.csv'
        }

        for name, filename in baseline_files.items():
            file_path = tables_dir / filename
            if file_path.exists():
                df = pd.read_csv(file_path, encoding='utf-8-sig')
                df['date'] = pd.to_datetime(df['date'])
                df = df.set_index('date')
                baselines[name] = df
                print(f"✓ Loaded {name} baseline data: {len(df)} rows")
            else:
                print(f"✗ Not found {name} baseline file: {file_path}")

        return baselines

    def load_metrics(self) -> pd.DataFrame:
        """Load performance metrics"""
        metrics_file = self.root / "outputs" / "metrics" / "strategy_metrics.csv"

        if metrics_file.exists():
            df = pd.read_csv(metrics_file, encoding='utf-8-sig', index_col=0)
            print(f"✓ Loaded performance metrics: {len(df)} models")
            return df
        else:
            print(f"✗ Not found metrics file: {metrics_file}")
            return pd.DataFrame()

    def load_features(self) -> pd.DataFrame:
        """Load feature data"""
        features_file = self.root / "outputs" / "tables" / "raw_features.csv"

        if features_file.exists():
            df = pd.read_csv(features_file, encoding='utf-8-sig')
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date')
            print(f"✓ Loaded feature data: {df.shape[0]} rows × {df.shape[1]} columns")
            return df
        else:
            print(f"✗ Not found features file: {features_file}")
            return pd.DataFrame()

    def load_prices(self) -> pd.DataFrame:
        """Load price data"""
        prices_file = self.root / "outputs" / "tables" / "clean_prices.csv"

        if prices_file.exists():
            df = pd.read_csv(prices_file, encoding='utf-8-sig')
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date')
            print(f"✓ Loaded price data: {len(df)} rows")
            return df
        else:
            print(f"✗ Not found price file: {prices_file}")
            return pd.DataFrame()

    # ==================== 可视化函数 ====================

    def plot_metrics_comparison(self, metrics: pd.DataFrame, save_path: Optional[Path] = None):
        """
        1. 成绩汇总对比柱状图

        展示所有模型的关键指标对比（累计收益率、最大回撤、夏普比率）
        """
        if metrics.empty:
            print("No metrics data, skipping comparison chart")
            return

        if save_path is None:
            save_path = self.output_dir / "01_metrics_comparison.png"

        # 准备数据
        models_order = ['ridge', 'lightgbm', 'tqnet', 'patchtst', 'buy_hold', 'dual_ma']
        models_to_plot = [m for m in models_order if m in metrics.index]

        metrics_subset = metrics.loc[models_to_plot]

        # 创建图表
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.02)

        # 1. 累计收益率
        ax = axes[0]
        bars = ax.bar(range(len(models_to_plot)),
                      metrics_subset['total_return'] * 100,
                      color=[self.colors[m] for m in models_to_plot],
                      alpha=0.8, edgecolor='black', linewidth=1.2)
        ax.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.3)
        ax.set_xlabel('Model', fontsize=11)
        ax.set_ylabel('Total Return (%)', fontsize=11)
        ax.set_title('Total Return', fontsize=12, fontweight='bold')
        ax.set_xticks(range(len(models_to_plot)))
        ax.set_xticklabels([self.model_names[m] for m in models_to_plot], rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        # 添加数值标签
        for i, (bar, val) in enumerate(zip(bars, metrics_subset['total_return'] * 100)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.1f}%',
                   ha='center', va='bottom' if height > 0 else 'top',
                   fontsize=9, fontweight='bold')

        # 2. 最大回撤
        ax = axes[1]
        bars = ax.bar(range(len(models_to_plot)),
                      metrics_subset['max_drawdown'] * 100,
                      color=[self.colors[m] for m in models_to_plot],
                      alpha=0.8, edgecolor='black', linewidth=1.2)
        ax.set_xlabel('Model', fontsize=11)
        ax.set_ylabel('Max Drawdown (%)', fontsize=11)
        ax.set_title('Max Drawdown (lower is better)', fontsize=12, fontweight='bold')
        ax.set_xticks(range(len(models_to_plot)))
        ax.set_xticklabels([self.model_names[m] for m in models_to_plot], rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        for i, (bar, val) in enumerate(zip(bars, metrics_subset['max_drawdown'] * 100)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.1f}%',
                   ha='center', va='bottom',
                   fontsize=9, fontweight='bold')

        # 3. 夏普比率
        ax = axes[2]
        sharpe_data = metrics_subset['sharpe_rf0'].fillna(0)
        bars = ax.bar(range(len(models_to_plot)),
                      sharpe_data,
                      color=[self.colors[m] for m in models_to_plot],
                      alpha=0.8, edgecolor='black', linewidth=1.2)
        ax.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.3)
        ax.set_xlabel('Model', fontsize=11)
        ax.set_ylabel('Sharpe Ratio', fontsize=11)
        ax.set_title('Sharpe Ratio (risk-adjusted)', fontsize=12, fontweight='bold')
        ax.set_xticks(range(len(models_to_plot)))
        ax.set_xticklabels([self.model_names[m] for m in models_to_plot], rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        for i, (bar, val) in enumerate(zip(bars, sharpe_data)):
            height = bar.get_height()
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.2f}',
                       ha='center', va='bottom' if height > 0 else 'top',
                       fontsize=9, fontweight='bold')

        plt.tight_layout()
        plt.savefig(save_path, dpi=180, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved metrics comparison: {save_path}")

    def plot_equity_and_drawdown(self, baselines: Dict[str, pd.DataFrame],
                                  predictions: Dict[str, pd.DataFrame],
                                  save_path: Optional[Path] = None):
        """
        2. 净值与回撤曲线对比图

        上图：所有模型的净值曲线
        下图：所有模型的回撤曲线
        """
        if save_path is None:
            save_path = self.output_dir / "02_equity_drawdown.png"

        fig = plt.figure(figsize=(14, 9))
        gs = GridSpec(2, 1, height_ratios=[1.2, 1], hspace=0.25)

        ax_equity = fig.add_subplot(gs[0])
        ax_drawdown = fig.add_subplot(gs[1], sharex=ax_equity)

        # 绘制基准策略
        for name, df in baselines.items():
            ax_equity.plot(df.index, df['nav'],
                          label=self.model_names[name],
                          color=self.colors[name],
                          linewidth=2, alpha=0.85)
            ax_drawdown.plot(df.index, df['drawdown'] * 100,
                            label=self.model_names[name],
                            color=self.colors[name],
                            linewidth=2, alpha=0.85)

        # 绘制ML模型（这里简化处理，实际应该从回测结果加载）
        # 由于没有直接的净值数据，我们显示基准即可
        # 如果有完整回测结果，应该在这里添加

        # 设置净值图
        ax_equity.set_ylabel('NAV', fontsize=12, fontweight='bold')
        ax_equity.set_title('Portfolio NAV (2025-10-10 to 2026-10-23)',
                           fontsize=14, fontweight='bold', pad=15)
        ax_equity.axhline(1.0, color='black', linestyle='--', linewidth=0.8, alpha=0.4)
        ax_equity.grid(True, alpha=0.3, linestyle='--')
        ax_equity.legend(loc='upper left', framealpha=0.95, fontsize=10)
        ax_equity.set_ylim(bottom=0.5)

        # 设置回撤图
        ax_drawdown.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax_drawdown.set_ylabel('Drawdown (%)', fontsize=12, fontweight='bold')
        ax_drawdown.set_title('Drawdown', fontsize=14, fontweight='bold', pad=15)
        ax_drawdown.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.4)
        ax_drawdown.grid(True, alpha=0.3, linestyle='--')
        ax_drawdown.legend(loc='lower left', framealpha=0.95, fontsize=10)
        ax_drawdown.fill_between(ax_drawdown.get_xlim(), -50, 0, alpha=0.05, color='red')

        # 格式化X轴
        ax_drawdown.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax_drawdown.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(ax_drawdown.xaxis.get_majorticklabels(), rotation=45, ha='right')

        plt.tight_layout()
        plt.savefig(save_path, dpi=180, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved equity/drawdown chart: {save_path}")

    def plot_prediction_vs_actual(self, predictions: Dict[str, pd.DataFrame],
                                   prices: pd.DataFrame,
                                   save_path: Optional[Path] = None):
        """
        3. 预测vs真实价格对比图

        展示各模型的预测价格与实际价格的对比
        """
        if not predictions or prices.empty:
            print("No prediction or price data, skipping price chart")
            return

        if save_path is None:
            save_path = self.output_dir / "03_prediction_vs_actual.png"

        # 创建子图
        n_models = len(predictions)
        fig, axes = plt.subplots(n_models, 1, figsize=(14, 4 * n_models), sharex=True)
        if n_models == 1:
            axes = [axes]

        fig.suptitle('Predicted vs Actual Close', fontsize=16, fontweight='bold', y=0.995)

        for ax, (model_name, pred_df) in zip(axes, predictions.items()):
            # 合并预测和实际价格
            plot_df = pred_df.copy()
            plot_df = plot_df.set_index('date') if 'date' in plot_df.columns else plot_df

            # 绘制实际价格
            ax.plot(plot_df.index, plot_df['close'],
                   label='Actual close', color='black', linewidth=2, alpha=0.7)

            # 绘制预测价格
            if 'pred_close' in plot_df.columns:
                ax.plot(plot_df.index, plot_df['pred_close'],
                       label='Predicted close', color=self.colors[model_name],
                       linewidth=1.5, alpha=0.8, linestyle='--')

            ax.set_ylabel('Index level (points)', fontsize=11)
            ax.set_title(f'{self.model_names[model_name]}', fontsize=12, fontweight='bold')
            ax.legend(loc='upper left', framealpha=0.95)
            ax.grid(True, alpha=0.3, linestyle='--')

        axes[-1].set_xlabel('Date', fontsize=11)
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=45, ha='right')

        plt.tight_layout()
        plt.savefig(save_path, dpi=180, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved predicted vs actual chart: {save_path}")

    def plot_feature_correlation(self, features: pd.DataFrame,
                                  save_path: Optional[Path] = None):
        """
        4. 特征相关性热力图

        展示B构造的18个特征之间的相关性
        """
        if features.empty:
            print("No feature data, skipping heatmap")
            return

        if save_path is None:
            save_path = self.output_dir / "04_feature_correlation.png"

        # 只用 2025-10-10 及之前的历史期（训练+验证），不含测试期
        train_features = features.loc[:'2025-10-10'].dropna()

        if train_features.empty:
            print("Training features empty, skipping heatmap")
            return

        # 计算相关性矩阵
        corr_matrix = train_features.corr()

        # 创建图表
        fig, ax = plt.subplots(figsize=(14, 12))

        # 绘制热力图
        # 只用 matplotlib 画热力图，不额外依赖 seaborn
        im = ax.imshow(corr_matrix.values, cmap='RdBu_r', vmin=-1, vmax=1)
        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Correlation')
        labels = list(corr_matrix.columns)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                v = corr_matrix.values[i, j]
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7,
                        color='white' if abs(v) > 0.6 else 'black')

        ax.set_title('Feature Correlation (train + validation, 2010-06-01 to 2025-10-10)',
                    fontsize=14, fontweight='bold', pad=15)

        # 旋转标签
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=9)

        plt.tight_layout()
        plt.savefig(save_path, dpi=180, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved feature heatmap: {save_path}")

    def plot_trading_signals(self, baselines: Dict[str, pd.DataFrame],
                             prices: pd.DataFrame,
                             save_path: Optional[Path] = None):
        """
        5. 买卖点标注图

        在价格曲线上标注策略的买入卖出信号点
        """
        if not baselines or prices.empty:
            print("No baseline or price data, skipping signal chart")
            return

        if save_path is None:
            save_path = self.output_dir / "05_trading_signals.png"

        # 使用双均线策略作为示例
        if 'dual_ma' not in baselines:
            print("No dual MA data, skipping signal chart")
            return

        dual_ma_df = baselines['dual_ma']

        # 创建图表
        fig, ax = plt.subplots(figsize=(14, 7))

        # 测试期价格
        test_prices = prices.loc['2025-10-10':'2026-10-23']

        # 绘制价格曲线
        ax.plot(test_prices.index, test_prices['close'],
               label='ChiNext Index close', color='#1f77b4',
               linewidth=2, alpha=0.8)

        # 标注买卖点（基于仓位变化）
        if 'current_weight' in dual_ma_df.columns:
            weight_changes = dual_ma_df['current_weight'].diff()

            # 买入信号（仓位从0到1）
            buy_signals = dual_ma_df[weight_changes > 0.5]
            if not buy_signals.empty:
                buy_prices = test_prices.loc[buy_signals.index, 'close']
                ax.scatter(buy_signals.index, buy_prices,
                          marker='^', s=150, color='#2ca02c',
                          label='Buy', zorder=5, edgecolors='black', linewidth=1.5)

            # 卖出信号（仓位从1到0）
            sell_signals = dual_ma_df[weight_changes < -0.5]
            if not sell_signals.empty:
                sell_prices = test_prices.loc[sell_signals.index, 'close']
                ax.scatter(sell_signals.index, sell_prices,
                          marker='v', s=150, color='#d62728',
                          label='Sell', zorder=5, edgecolors='black', linewidth=1.5)

        ax.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax.set_ylabel('Index level (points)', fontsize=12, fontweight='bold')
        ax.set_title('Dual MA Trading Signals (2025-10-10 to 2026-10-23)',
                    fontsize=14, fontweight='bold', pad=15)
        ax.legend(loc='best', framealpha=0.95, fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')

        # 格式化X轴
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        plt.tight_layout()
        plt.savefig(save_path, dpi=180, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved trading signal chart: {save_path}")

    def create_metrics_summary_table(self, metrics: pd.DataFrame,
                                      save_path: Optional[Path] = None):
        """
        6. 生成成绩汇总表格（CSV格式）

        保存详细的成绩指标表格供报告使用
        """
        if metrics.empty:
            print("No metrics data, skipping summary table")
            return

        if save_path is None:
            save_path = self.output_dir / "metrics_summary.csv"

        # 选择关键指标
        key_metrics = ['total_return', 'annual_return', 'max_drawdown',
                      'sharpe_rf0', 'calmar', 'final_equity', 'trade_count']

        summary = metrics[key_metrics].copy()

        # 转换为百分比格式
        for col in ['total_return', 'annual_return', 'max_drawdown']:
            if col in summary.columns:
                summary[col] = summary[col] * 100

        # 重命名列
        summary.columns = ['Total Return (%)', 'Annual Return (%)', 'Max Drawdown (%)',
                          'Sharpe', 'Calmar', 'Final Equity (CNY)', 'Trades']

        # 按累计收益率排序
        summary = summary.sort_values('Total Return (%)', ascending=False)

        # 保存
        summary.to_csv(save_path, encoding='utf-8-sig', float_format='%.2f')
        print(f"✓ Saved summary table: {save_path}")

        return summary

    # ==================== 主执行函数 ====================

    def generate_all_figures(self):
        """
        一键生成所有报告图表

        这是组长最常用的函数，执行后生成所有可视化结果
        """
        print("\n" + "="*60)
        print("Generating report figures...")
        print("="*60 + "\n")

        # 加载数据
        print("[1/6] Loading data...")
        predictions = self.load_predictions()
        baselines = self.load_baselines()
        metrics = self.load_metrics()
        features = self.load_features()
        prices = self.load_prices()

        print("\n" + "-"*60 + "\n")

        # 生成图表
        print("[2/6] Metrics comparison...")
        self.plot_metrics_comparison(metrics)

        print("\n[3/6] Equity and drawdown...")
        self.plot_equity_and_drawdown(baselines, predictions)

        print("\n[4/6] Predicted vs actual...")
        self.plot_prediction_vs_actual(predictions, prices)

        print("\n[5/6] Feature correlation...")
        self.plot_feature_correlation(features)

        print("\n[6/6] Trading signals...")
        self.plot_trading_signals(baselines, prices)

        # 生成汇总表
        print("\n" + "-"*60 + "\n")
        print("Summary table...")
        self.create_metrics_summary_table(metrics)

        print("\n" + "="*60)
        print(f"✓ All figures generated")
        print(f"✓ Output directory: {self.output_dir}")
        print("="*60 + "\n")


def main():
    """主函数入口"""
    import sys

    # 获取项目根目录
    if len(sys.argv) > 1:
        project_root = Path(sys.argv[1])
    else:
        # 默认使用仓库根目录（src/ 的上一级）
        project_root = Path(__file__).resolve().parents[1]

    if not project_root.exists():
        print(f"Error: project directory not found: {project_root}")
        print(f"Usage: python -m src.evaluate [project_root]")
        sys.exit(1)

    # 创建评估器并生成所有图表
    evaluator = ProjectEvaluator(project_root)
    evaluator.generate_all_figures()

    print("\nAll figures saved to assets/")
    print("Ready to insert into the report.\n")


if __name__ == "__main__":
    main()

