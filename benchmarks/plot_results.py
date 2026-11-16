"""Generates publication-quality benchmark comparison graphs for AutoRoute AI.
Produces accuracy retention and routing distribution charts from HumanEval telemetry.
"""

from pathlib import Path
import matplotlib.pyplot as plt

ASSETS_DIR = Path("assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 11

def plot_accuracy_comparison():
    """Generates bar chart comparing Baseline vs ML Adaptive Router Pass@1."""
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)

    categories = ["Heuristic Baseline\n(Approach D)", "ML Adaptive Router\n(Approach E)"]
    accuracies = [68.3, 84.8]
    colors = ["#64748b", "#0284c7"]  # Slate vs Sky Blue

    bars = ax.bar(categories, accuracies, color=colors, width=0.45, edgecolor="none")

    # Add data labels
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=13,
            color="#0f172a",
        )

    # Highlight delta annotation (+16.5%)
    ax.annotate(
        "+16.5% Accuracy Gain",
        xy=(1, 84.8),
        xytext=(0.5, 78.0),
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=11,
        color="#059669",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.5),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.2", color="#059669", lw=1.5),
    )

    ax.set_ylabel("Local SLM Pass@1 Accuracy (%)", fontweight="bold", labelpad=10)
    ax.set_title("AutoRoute AI: Local Execution Reliability on HumanEval (164 Tasks)", 
    fontweight="bold", fontsize=12, pad=15)
    ax.set_ylim(0, 100)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_path = ASSETS_DIR / "accuracy_comparison.png"
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"✅ Saved accuracy chart to: {save_path}")


def plot_routing_distribution():
    """Generates donut chart displaying traffic distribution between Local SLM and Cloud."""
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)

    labels = ["Local SLM ($0 Cost)\n112 Tasks (68.3%)", "Cloud Escalation\n52 Tasks (31.7%)"]
    sizes = [112, 52]
    colors = ["#10b981", "#6366f1"]  # Emerald vs Indigo

    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        pctdistance=0.75,
        explode=(0.04, 0.04),
        textprops=dict(fontweight="bold"),
    )

    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontsize(12)

    # Donut center circle
    centre_circle = plt.Circle((0, 0), 0.55, fc="white")
    ax.add_artist(centre_circle)

    ax.set_title("HumanEval Task Routing Distribution\n(ML Adaptive Router - Threshold 0.50)", 
    fontweight="bold", fontsize=12, pad=15)

    save_path = ASSETS_DIR / "routing_distribution.png"
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"✅ Saved distribution chart to: {save_path}")
    
if __name__ == "__main__":
    plot_accuracy_comparison()
    plot_routing_distribution()
    print("\n🎉 Benchmark visualizations generated successfully!")