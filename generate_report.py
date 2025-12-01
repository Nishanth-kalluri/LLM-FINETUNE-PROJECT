"""
Report Generator - Compiles all experiment results into a comprehensive report.

Usage:
    python generate_report.py
    python generate_report.py --experiments_dir experiments
    python generate_report.py --output report.html
"""

import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
import pandas as pd

# Try to import plotting libraries
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("⚠️ matplotlib not found - plots will be skipped")


def load_all_experiments(metrics_dir: Path) -> List[Dict]:
    """Load all experiment JSON files."""
    experiments = []
    
    if not metrics_dir.exists():
        print(f"❌ Metrics directory not found: {metrics_dir}")
        return experiments
    
    for json_file in sorted(metrics_dir.glob("*.json")):
        if "ERROR" in json_file.name:
            continue  # Skip error files
        
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
                data['filename'] = json_file.name
                experiments.append(data)
        except Exception as e:
            print(f"⚠️ Error loading {json_file.name}: {e}")
    
    return experiments


def create_summary_table(experiments: List[Dict]) -> pd.DataFrame:
    """Create a summary DataFrame from all experiments."""
    rows = []
    
    for exp in experiments:
        summary = exp.get('summary', {})
        config = exp.get('config', {})
        
        row = {
            'Model': summary.get('display_name', 'Unknown'),
            'Model Key': summary.get('model_key', 'unknown'),
            'Tier': summary.get('tier', 'N/A'),
            'Best Val Acc': summary.get('best_val_acc', 0),
            'Final Val Acc': summary.get('final_val_acc', 0),
            'Final Train Acc': summary.get('final_train_acc', 0),
            'Best Epoch': summary.get('best_val_acc_epoch', 0),
            'Total Epochs': summary.get('total_epochs', 0),
            'Training Time (min)': summary.get('total_training_time_minutes', 0),
            'Batch Size': config.get('batch_size', 'N/A'),
            'Max Length': config.get('max_length', 'N/A'),
            'Peak GPU (GB)': summary.get('peak_gpu_memory_gb', 'N/A'),
            'Timestamp': summary.get('timestamp', 'N/A'),
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Sort by best validation accuracy (descending)
    if len(df) > 0:
        df = df.sort_values('Best Val Acc', ascending=False)
    
    return df


def create_epoch_comparison_data(experiments: List[Dict]) -> Dict[str, List[Dict]]:
    """Extract epoch-by-epoch data for all models."""
    epoch_data = {}
    
    for exp in experiments:
        summary = exp.get('summary', {})
        model_key = summary.get('model_key', 'unknown')
        display_name = summary.get('display_name', model_key)
        epochs = exp.get('epochs', [])
        
        epoch_data[display_name] = epochs
    
    return epoch_data


def plot_comparison_charts(experiments: List[Dict], output_dir: Path):
    """Generate comparison plots."""
    if not HAS_MATPLOTLIB:
        print("⚠️ Skipping plots - matplotlib not available")
        return
    
    epoch_data = create_epoch_comparison_data(experiments)
    
    if not epoch_data:
        print("⚠️ No epoch data to plot")
        return
    
    # Color palette
    colors = plt.cm.tab10.colors
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Validation Accuracy over Epochs
    ax1 = axes[0, 0]
    for i, (model_name, epochs) in enumerate(epoch_data.items()):
        if epochs:
            x = [e['epoch'] + 1 for e in epochs]
            y = [e['val_acc'] for e in epochs]
            ax1.plot(x, y, 'o-', label=model_name, color=colors[i % len(colors)], 
                    linewidth=2, markersize=6)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Validation Accuracy', fontsize=12)
    ax1.set_title('Validation Accuracy Over Epochs', fontsize=14, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Validation Loss over Epochs
    ax2 = axes[0, 1]
    for i, (model_name, epochs) in enumerate(epoch_data.items()):
        if epochs:
            x = [e['epoch'] + 1 for e in epochs]
            y = [e['val_loss'] for e in epochs]
            ax2.plot(x, y, 'o-', label=model_name, color=colors[i % len(colors)],
                    linewidth=2, markersize=6)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Loss', fontsize=12)
    ax2.set_title('Validation Loss Over Epochs', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Training vs Validation Accuracy (final epoch)
    ax3 = axes[1, 0]
    model_names = []
    train_accs = []
    val_accs = []
    for model_name, epochs in epoch_data.items():
        if epochs:
            model_names.append(model_name)
            train_accs.append(epochs[-1]['train_acc'])
            val_accs.append(epochs[-1]['val_acc'])
    
    if model_names:
        x = range(len(model_names))
        width = 0.35
        ax3.bar([i - width/2 for i in x], train_accs, width, label='Train Acc', color='steelblue')
        ax3.bar([i + width/2 for i in x], val_accs, width, label='Val Acc', color='darkorange')
        ax3.set_ylabel('Accuracy', fontsize=12)
        ax3.set_title('Final Epoch: Train vs Validation Accuracy', fontsize=14, fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(model_names, rotation=45, ha='right', fontsize=9)
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Best Validation Accuracy Bar Chart
    ax4 = axes[1, 1]
    summary_df = create_summary_table(experiments)
    if len(summary_df) > 0:
        models = summary_df['Model'].tolist()
        best_accs = summary_df['Best Val Acc'].tolist()
        bar_colors = [colors[i % len(colors)] for i in range(len(models))]
        
        bars = ax4.barh(models, best_accs, color=bar_colors, edgecolor='black', linewidth=0.5)
        ax4.set_xlabel('Best Validation Accuracy', fontsize=12)
        ax4.set_title('Best Validation Accuracy Comparison', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for bar, acc in zip(bars, best_accs):
            ax4.text(acc + 0.005, bar.get_y() + bar.get_height()/2,
                    f'{acc:.4f}', va='center', fontsize=10)
    
    plt.tight_layout()
    
    # Save plots
    plot_path = output_dir / 'experiment_comparison.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"📊 Plot saved: {plot_path}")
    
    plt.close()


def generate_markdown_report(experiments: List[Dict], output_path: Path):
    """Generate a markdown report."""
    summary_df = create_summary_table(experiments)
    
    report = []
    report.append("# 🔬 LLM Classification - Experiment Report\n")
    report.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    report.append(f"**Total Experiments:** {len(experiments)}\n\n")
    
    # Best Model Highlight
    if len(summary_df) > 0:
        best_row = summary_df.iloc[0]
        report.append("## 🏆 Best Model\n")
        report.append(f"- **Model:** {best_row['Model']}\n")
        report.append(f"- **Best Validation Accuracy:** {best_row['Best Val Acc']:.4f}\n")
        report.append(f"- **Training Time:** {best_row['Training Time (min)']:.1f} minutes\n\n")
    
    # Summary Table
    report.append("## 📊 Results Summary\n\n")
    report.append("| Rank | Model | Tier | Best Val Acc | Train Acc | Time (min) | Max Len | GPU (GB) |\n")
    report.append("|------|-------|------|--------------|-----------|------------|---------|----------|\n")
    
    for i, (_, row) in enumerate(summary_df.iterrows(), 1):
        report.append(f"| {i} | {row['Model']} | {row['Tier']} | "
                     f"{row['Best Val Acc']:.4f} | {row['Final Train Acc']:.4f} | "
                     f"{row['Training Time (min)']:.1f} | {row['Max Length']} | "
                     f"{row['Peak GPU (GB)']} |\n")
    
    report.append("\n")
    
    # Epoch-by-Epoch Details
    report.append("## 📈 Training Progress (Per Model)\n\n")
    
    for exp in experiments:
        summary = exp.get('summary', {})
        epochs = exp.get('epochs', [])
        
        if not epochs:
            continue
        
        report.append(f"### {summary.get('display_name', 'Unknown')}\n\n")
        report.append(f"- **Model:** `{summary.get('model_name', 'N/A')}`\n")
        report.append(f"- **Description:** {exp.get('config', {}).get('description', 'N/A')}\n")
        report.append(f"- **Best Epoch:** {summary.get('best_val_acc_epoch', 0) + 1}\n\n")
        
        report.append("| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Time (s) |\n")
        report.append("|-------|------------|-----------|----------|---------|----------|\n")
        
        for epoch in epochs:
            report.append(f"| {epoch['epoch'] + 1} | "
                         f"{epoch['train_loss']:.4f} | {epoch['train_acc']:.4f} | "
                         f"{epoch['val_loss']:.4f} | {epoch['val_acc']:.4f} | "
                         f"{epoch['epoch_time_seconds']:.1f} |\n")
        
        report.append("\n")
    
    # Recommendations
    report.append("## 💡 Recommendations\n\n")
    
    if len(summary_df) > 0:
        best = summary_df.iloc[0]
        report.append(f"1. **Best Model:** {best['Model']} achieved the highest validation accuracy of {best['Best Val Acc']:.4f}\n")
        
        if len(summary_df) > 1:
            # Find fastest model with reasonable accuracy
            df_sorted_time = summary_df.sort_values('Training Time (min)')
            fast_model = df_sorted_time.iloc[0]
            report.append(f"2. **Fastest Model:** {fast_model['Model']} trained in {fast_model['Training Time (min)']:.1f} min "
                         f"with {fast_model['Best Val Acc']:.4f} accuracy\n")
        
        # Check for overfitting
        overfit_models = summary_df[summary_df['Final Train Acc'] - summary_df['Final Val Acc'] > 0.1]
        if len(overfit_models) > 0:
            report.append(f"3. **Potential Overfitting:** {', '.join(overfit_models['Model'].tolist())} show large train-val gap\n")
    
    report.append("\n---\n")
    report.append(f"*Report generated by `generate_report.py`*\n")
    
    # Write report
    with open(output_path, 'w', encoding='utf-8') as f:
        f.writelines(report)
    
    print(f"📄 Report saved: {output_path}")


def generate_csv_report(experiments: List[Dict], output_dir: Path):
    """Generate CSV files for further analysis."""
    # Summary CSV
    summary_df = create_summary_table(experiments)
    summary_path = output_dir / 'experiment_summary.csv'
    summary_df.to_csv(summary_path, index=False)
    print(f"📊 Summary CSV saved: {summary_path}")
    
    # Detailed epochs CSV
    all_epochs = []
    for exp in experiments:
        summary = exp.get('summary', {})
        model_name = summary.get('display_name', 'Unknown')
        
        for epoch in exp.get('epochs', []):
            epoch_row = epoch.copy()
            epoch_row['model'] = model_name
            epoch_row['model_key'] = summary.get('model_key', 'unknown')
            all_epochs.append(epoch_row)
    
    if all_epochs:
        epochs_df = pd.DataFrame(all_epochs)
        epochs_path = output_dir / 'experiment_epochs.csv'
        epochs_df.to_csv(epochs_path, index=False)
        print(f"📊 Epochs CSV saved: {epochs_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate experiment report')
    parser.add_argument('--experiments_dir', type=str, default='experiments',
                       help='Directory containing experiment results')
    parser.add_argument('--output', type=str, default=None,
                       help='Output report filename (default: experiments/REPORT.md)')
    
    args = parser.parse_args()
    
    experiments_dir = Path(args.experiments_dir)
    metrics_dir = experiments_dir / 'experiment_metrics'
    
    print("=" * 60)
    print("📋 Generating Experiment Report")
    print("=" * 60)
    print(f"📁 Looking for experiments in: {metrics_dir}")
    
    # Load all experiments
    experiments = load_all_experiments(metrics_dir)
    
    if not experiments:
        print("\n❌ No experiments found!")
        print(f"   Run experiments first: python model_experiments.py --model bert-base")
        return
    
    print(f"✅ Found {len(experiments)} experiment(s)")
    
    # Generate outputs
    output_path = Path(args.output) if args.output else experiments_dir / 'REPORT.md'
    
    # Generate all reports
    generate_markdown_report(experiments, output_path)
    generate_csv_report(experiments, experiments_dir)
    plot_comparison_charts(experiments, experiments_dir)
    
    # Print quick summary
    print("\n" + "=" * 60)
    print("📊 QUICK SUMMARY")
    print("=" * 60)
    
    summary_df = create_summary_table(experiments)
    for i, (_, row) in enumerate(summary_df.iterrows(), 1):
        emoji = "🥇" if i == 1 else ("🥈" if i == 2 else ("🥉" if i == 3 else "  "))
        print(f"{emoji} {i}. {row['Model']:20} - Val Acc: {row['Best Val Acc']:.4f} ({row['Training Time (min)']:.1f} min)")
    
    print("\n✅ Report generation complete!")


if __name__ == "__main__":
    main()
