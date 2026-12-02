import json
from pathlib import Path
from typing import Dict, Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_metrics(metrics_path: Path) -> Optional[Dict[str, Any]]:
    if not metrics_path.exists():
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_comparison_charts(
    baseline_path: str = "reports/metrics/baseline_metrics.json",
    optimized_path: str = "reports/metrics/optimized_metrics.json",
    output_dir: str = "reports/figures"
) -> None:
    """
    Генерирует наглядные диаграммы сравнения Baseline и Optimized моделей:
    1. Качество поиска (Hit@1, Hit@3, Hit@5, MRR).
    2. Фактическая точность (Faithfulness, Verified, Hallucinations).
    3. Компромисс скорость-качество.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    b_data = load_metrics(Path(baseline_path))
    o_data = load_metrics(Path(optimized_path))
    
    if not b_data or not o_data:
        print(f"Ошибка: Не найдены файлы метрик: {baseline_path} или {optimized_path}")
        return

    # Настройки стиля графиков
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams.update({"font.size": 11, "font.family": "sans-serif"})

    # -------------------------------------------------------------
    # График 1: Сравнение качества Retrieval (Hit@k и MRR)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
    metrics_names = ["Hit@1", "Hit@3", "Hit@5", "MRR", "Code_Acc"]
    b_ret = [
        b_data["retrieval"]["Hit@1"] * 100,
        b_data["retrieval"]["Hit@3"] * 100,
        b_data["retrieval"]["Hit@5"] * 100,
        b_data["retrieval"]["MRR"] * 100,
        b_data["retrieval"]["Code_Accuracy"] * 100
    ]
    o_ret = [
        o_data["retrieval"]["Hit@1"] * 100,
        o_data["retrieval"]["Hit@3"] * 100,
        o_data["retrieval"]["Hit@5"] * 100,
        o_data["retrieval"]["MRR"] * 100,
        o_data["retrieval"]["Code_Accuracy"] * 100
    ]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    rects1 = ax.bar(x - width/2, b_ret, width, label="Baseline (Dense SBERT)", color="#4A90E2", edgecolor="black", linewidth=0.8)
    rects2 = ax.bar(x + width/2, o_ret, width, label="Optimized (Hybrid BM25+SBERT)", color="#2ECC71", edgecolor="black", linewidth=0.8)
    
    ax.set_ylabel("Качество (%)", fontsize=12, fontweight="bold")
    ax.set_title("Сравнение поисковой точности: Baseline vs Оптимизированный Hybrid RAG", fontsize=13, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(["Hit@1", "Hit@3", "Hit@5", "MRR (x100)", "Code Accuracy"], fontsize=11)
    ax.set_ylim(0, 115)
    ax.legend(loc="upper left", frameon=True, shadow=True)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    
    # Добавление меток значений над столбцами
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, fontweight="bold")
            
    autolabel(rects1)
    autolabel(rects2)
    
    fig.tight_layout()
    chart1_path = out_dir / "retrieval_comparison.png"
    fig.savefig(chart1_path)
    plt.close(fig)
    print(f"График сохранен: {chart1_path}")

    # -------------------------------------------------------------
    # График 2: Фактическая точность и галлюцинации (Faithfulness)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    f_metrics = ["Faithfulness Score", "Verified Rate", "Hallucination Rate"]
    b_f = [
        b_data["faithfulness"]["mean_faithfulness_score"] * 100,
        b_data["faithfulness"]["verified_rate"] * 100,
        b_data["faithfulness"]["hallucination_rate"] * 100
    ]
    o_f = [
        o_data["faithfulness"]["mean_faithfulness_score"] * 100,
        o_data["faithfulness"]["verified_rate"] * 100,
        o_data["faithfulness"]["hallucination_rate"] * 100
    ]
    
    x_f = np.arange(len(f_metrics))
    rects1 = ax.bar(x_f - width/2, b_f, width, label="Baseline RAG", color="#E67E22", edgecolor="black", linewidth=0.8)
    rects2 = ax.bar(x_f + width/2, o_f, width, label="Hybrid + Guard", color="#27AE60", edgecolor="black", linewidth=0.8)
    
    ax.set_ylabel("Доля ответов (%)", fontsize=12, fontweight="bold")
    ax.set_title("Метрики правовой достоверности и снижения галлюцинаций", fontsize=13, fontweight="bold", pad=15)
    ax.set_xticks(x_f)
    ax.set_xticklabels(f_metrics, fontsize=11)
    ax.set_ylim(0, 115)
    ax.legend(loc="upper right", frameon=True, shadow=True)
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    
    autolabel(rects1)
    autolabel(rects2)
    
    fig.tight_layout()
    chart2_path = out_dir / "faithfulness_comparison.png"
    fig.savefig(chart2_path)
    plt.close(fig)
    print(f"График сохранен: {chart2_path}")

    # -------------------------------------------------------------
    # График 3: Trade-off Время vs MRR
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    
    b_ret_time_ms = b_data["latency_and_throughput"]["mean_retrieval_sec"] * 1000
    o_ret_time_ms = o_data["latency_and_throughput"]["mean_retrieval_sec"] * 1000
    
    ax.scatter([b_ret_time_ms], [b_data["retrieval"]["MRR"] * 100], color="#4A90E2", s=250, zorder=5, label="Baseline (Dense SBERT)")
    ax.scatter([o_ret_time_ms], [o_data["retrieval"]["MRR"] * 100], color="#2ECC71", s=250, zorder=5, label="Optimized (Hybrid BM25+SBERT)")
    
    ax.annotate(
        f"Baseline:\n{b_ret_time_ms:.1f} мс | MRR: {b_data['retrieval']['MRR']:.3f}",
        (b_ret_time_ms, b_data["retrieval"]["MRR"] * 100),
        xytext=(15, -25), textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color="black", lw=1),
        fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#EBF5FB", ec="#4A90E2", lw=1)
    )
    
    ax.annotate(
        f"Hybrid RRF:\n{o_ret_time_ms:.1f} мс | MRR: {o_data['retrieval']['MRR']:.3f}",
        (o_ret_time_ms, o_data["retrieval"]["MRR"] * 100),
        xytext=(-140, 20), textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color="black", lw=1),
        fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#EAFAF1", ec="#2ECC71", lw=1)
    )
    
    ax.set_xlabel("Время поиска на запрос (мс)", fontsize=12, fontweight="bold")
    ax.set_ylabel("MRR (Mean Reciprocal Rank x100)", fontsize=12, fontweight="bold")
    ax.set_title("Компромисс: Время поиска (Latency) vs Качество поиска (MRR)", fontsize=13, fontweight="bold", pad=15)
    
    padding_x = max(10, abs(o_ret_time_ms - b_ret_time_ms) * 0.5)
    ax.set_xlim(min(b_ret_time_ms, o_ret_time_ms) - padding_x, max(b_ret_time_ms, o_ret_time_ms) + padding_x)
    ax.set_ylim(min(b_data["retrieval"]["MRR"], o_data["retrieval"]["MRR"]) * 100 - 15, 105)
    
    ax.legend(loc="lower right", frameon=True, shadow=True)
    ax.grid(True, linestyle="--", alpha=0.7)
    
    fig.tight_layout()
    chart3_path = out_dir / "speed_quality_tradeoff.png"
    fig.savefig(chart3_path)
    plt.close(fig)
    print(f"График сохранен: {chart3_path}")
    
    # Генерация Markdown таблицы сравнения
    table_md = f"""# Сравнительный анализ: Baseline vs Optimized Hybrid RAG

| Метрика | Baseline (Dense SBERT) | Optimized (Hybrid BM25+SBERT) | Дельта (Δ) | Относительный прирост |
| :--- | :---: | :---: | :---: | :---: |
| **Hit@1** | {b_data['retrieval']['Hit@1'] * 100:.1f}% | {o_data['retrieval']['Hit@1'] * 100:.1f}% | +{(o_data['retrieval']['Hit@1'] - b_data['retrieval']['Hit@1']) * 100:+.1f}% | +{(o_data['retrieval']['Hit@1'] - b_data['retrieval']['Hit@1']) / max(0.001, b_data['retrieval']['Hit@1']) * 100:.1f}% |
| **Hit@3** | {b_data['retrieval']['Hit@3'] * 100:.1f}% | {o_data['retrieval']['Hit@3'] * 100:.1f}% | +{(o_data['retrieval']['Hit@3'] - b_data['retrieval']['Hit@3']) * 100:+.1f}% | +{(o_data['retrieval']['Hit@3'] - b_data['retrieval']['Hit@3']) / max(0.001, b_data['retrieval']['Hit@3']) * 100:.1f}% |
| **Hit@5** | {b_data['retrieval']['Hit@5'] * 100:.1f}% | {o_data['retrieval']['Hit@5'] * 100:.1f}% | +{(o_data['retrieval']['Hit@5'] - b_data['retrieval']['Hit@5']) * 100:+.1f}% | +{(o_data['retrieval']['Hit@5'] - b_data['retrieval']['Hit@5']) / max(0.001, b_data['retrieval']['Hit@5']) * 100:.1f}% |
| **MRR** | {b_data['retrieval']['MRR']:.4f} | {o_data['retrieval']['MRR']:.4f} | {o_data['retrieval']['MRR'] - b_data['retrieval']['MRR']:+.4f} | +{(o_data['retrieval']['MRR'] - b_data['retrieval']['MRR']) / max(0.001, b_data['retrieval']['MRR']) * 100:.1f}% |
| **Code Accuracy** | {b_data['retrieval']['Code_Accuracy'] * 100:.1f}% | {o_data['retrieval']['Code_Accuracy'] * 100:.1f}% | +{(o_data['retrieval']['Code_Accuracy'] - b_data['retrieval']['Code_Accuracy']) * 100:+.1f}% | — |
| **Faithfulness Score** | {b_data['faithfulness']['mean_faithfulness_score'] * 100:.1f}% | {o_data['faithfulness']['mean_faithfulness_score'] * 100:.1f}% | +{(o_data['faithfulness']['mean_faithfulness_score'] - b_data['faithfulness']['mean_faithfulness_score']) * 100:+.1f}% | +{(o_data['faithfulness']['mean_faithfulness_score'] - b_data['faithfulness']['mean_faithfulness_score']) / max(0.001, b_data['faithfulness']['mean_faithfulness_score']) * 100:.1f}% |
| **Verified Citations** | {b_data['faithfulness']['verified_rate'] * 100:.1f}% | {o_data['faithfulness']['verified_rate'] * 100:.1f}% | +{(o_data['faithfulness']['verified_rate'] - b_data['faithfulness']['verified_rate']) * 100:+.1f}% | +{(o_data['faithfulness']['verified_rate'] - b_data['faithfulness']['verified_rate']) / max(0.001, b_data['faithfulness']['verified_rate']) * 100:.1f}% |
| **Hallucination Rate** | {b_data['faithfulness']['hallucination_rate'] * 100:.1f}% | {o_data['faithfulness']['hallucination_rate'] * 100:.1f}% | {(o_data['faithfulness']['hallucination_rate'] - b_data['faithfulness']['hallucination_rate']) * 100:+.1f}% | (Снижение галлюцинаций) |
| **Retrieval Latency** | {b_ret_time_ms:.1f} мс | {o_ret_time_ms:.1f} мс | +{o_ret_time_ms - b_ret_time_ms:+.1f} мс | Плата за гибридный скоринг |
| **Total Response Time** | {b_data['latency_and_throughput']['mean_total_latency_sec']:.2f} с | {o_data['latency_and_throughput']['mean_total_latency_sec']:.2f} с | {o_data['latency_and_throughput']['mean_total_latency_sec'] - b_data['latency_and_throughput']['mean_total_latency_sec']:+.2f} с | — |
"""
    table_path = Path("reports/metrics/comparison_table.md")
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table_md)
    print(f"Таблица сравнения сохранена: {table_path}")


if __name__ == "__main__":
    generate_comparison_charts()
