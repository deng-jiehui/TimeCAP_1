from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


REPO_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = REPO_ROOT / "artifacts" / "diagrams"
FONT_FALLBACK = ["DejaVu Sans", "Droid Sans Fallback"]


plt.rcParams["font.family"] = FONT_FALLBACK
plt.rcParams["axes.unicode_minus"] = False


def draw_box(ax, x, y, w, h, text, *, fc="#F8FAFC", ec="#334155", lw=1.8, size=13):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        color="#0F172A",
        wrap=True,
    )


def draw_arrow(ax, start, end, *, color="#475569", lw=1.8, style="-|>"):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=18,
        linewidth=lw,
        color=color,
        shrinkA=6,
        shrinkB=6,
        connectionstyle="arc3",
    )
    ax.add_patch(arrow)


def add_title(ax, title: str, subtitle: str | None = None):
    ax.text(
        0.5,
        0.97,
        title,
        ha="center",
        va="top",
        fontsize=22,
        fontweight="bold",
        transform=ax.transAxes,
        color="#0F172A",
    )
    if subtitle:
        ax.text(
            0.5,
            0.93,
            subtitle,
            ha="center",
            va="top",
            fontsize=11,
            transform=ax.transAxes,
            color="#475569",
        )


def setup_figure(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


def render_overview():
    fig, ax = setup_figure((18, 11))
    add_title(
        ax,
        "TimeCAP 总流程图",
        "按当前 /disk/dengjiehui/Projects/TimeCAP 仓库代码整理",
    )

    draw_box(ax, 0.05, 0.72, 0.18, 0.12, "原始数据集\nweather / finance / healthcare", fc="#E0F2FE", ec="#0369A1")
    draw_box(ax, 0.29, 0.72, 0.20, 0.12, "构建事件样本\n固定历史窗口 + 标签 + 事件索引", fc="#E0F2FE", ec="#0369A1")
    draw_arrow(ax, (0.23, 0.78), (0.29, 0.78))

    draw_box(ax, 0.55, 0.76, 0.18, 0.10, "LLM Contextualize\n`gpt_contextualize.ipynb`", fc="#FEF3C7", ec="#B45309")
    draw_box(ax, 0.78, 0.76, 0.16, 0.10, "生成摘要文本\n`gpt_summary/*.txt`", fc="#FEF3C7", ec="#B45309")
    draw_arrow(ax, (0.49, 0.80), (0.55, 0.81))
    draw_arrow(ax, (0.73, 0.81), (0.78, 0.81))

    draw_box(ax, 0.52, 0.50, 0.20, 0.10, "Encoder 数据读取\n`data_loader.py`\n读取: 时间窗 + gpt_summary", fc="#DCFCE7", ec="#15803D")
    draw_box(ax, 0.75, 0.50, 0.17, 0.10, "Encoder 训练/测试\n`run.py` + `exp.py`", fc="#DCFCE7", ec="#15803D")
    draw_box(ax, 0.75, 0.34, 0.17, 0.10, "样本 embedding\n`encoder/embeddings/*.pkl`", fc="#DCFCE7", ec="#15803D")
    draw_arrow(ax, (0.39, 0.72), (0.57, 0.60))
    draw_arrow(ax, (0.86, 0.76), (0.66, 0.60))
    draw_arrow(ax, (0.72, 0.55), (0.75, 0.55))
    draw_arrow(ax, (0.835, 0.50), (0.835, 0.44))

    draw_box(ax, 0.07, 0.40, 0.18, 0.10, "数值直预测分支\n`gpt_predict_time.ipynb`", fc="#FCE7F3", ec="#BE185D")
    draw_box(ax, 0.05, 0.24, 0.22, 0.10, "输出: `gpt_predict_time/*.txt`\n时间序列 baseline", fc="#FCE7F3", ec="#BE185D")
    draw_arrow(ax, (0.34, 0.72), (0.16, 0.50))
    draw_arrow(ax, (0.16, 0.40), (0.16, 0.34))

    draw_box(ax, 0.32, 0.24, 0.20, 0.10, "文本直预测分支\n`gpt_predict_text.ipynb`\nTimeCP", fc="#FCE7F3", ec="#BE185D")
    draw_box(ax, 0.32, 0.08, 0.20, 0.10, "输出: `gpt_predict_text/*.txt`\n只看 summary 的预测", fc="#FCE7F3", ec="#BE185D")
    draw_arrow(ax, (0.82, 0.76), (0.42, 0.34))
    draw_arrow(ax, (0.42, 0.24), (0.42, 0.18))

    draw_box(ax, 0.60, 0.18, 0.25, 0.12, "检索增强预测分支\n`gpt_predict_in-context.ipynb`\nTimeCAP", fc="#EDE9FE", ec="#6D28D9")
    draw_box(ax, 0.60, 0.03, 0.25, 0.10, "步骤: embedding 检索 top-k 训练样本\n再拼接“参考摘要 + outcome + 当前摘要”给 GPT-4", fc="#EDE9FE", ec="#6D28D9", size=12)
    draw_arrow(ax, (0.84, 0.34), (0.73, 0.30))
    draw_arrow(ax, (0.835, 0.34), (0.835, 0.30))
    draw_arrow(ax, (0.82, 0.76), (0.70, 0.30))
    draw_arrow(ax, (0.73, 0.18), (0.73, 0.13))

    fig.savefig(OUTPUT_DIR / "timecap_overview_cn.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def render_core_loop():
    fig, ax = setup_figure((16, 9))
    add_title(
        ax,
        "TimeCAP 核心检索与预测流程",
        "这一步对应 README 中的 P4: Prediction of TimeCAP",
    )

    draw_box(ax, 0.08, 0.68, 0.18, 0.12, "当前事件 i\n当前摘要\n`gpt_summary`", fc="#FEF3C7", ec="#B45309")
    draw_box(ax, 0.08, 0.44, 0.18, 0.12, "当前事件 i\n当前 embedding\n`encoder/embeddings`", fc="#DCFCE7", ec="#15803D")

    draw_box(ax, 0.36, 0.68, 0.18, 0.12, "训练集摘要库\n`gpt_summary`", fc="#FEF3C7", ec="#B45309")
    draw_box(ax, 0.36, 0.44, 0.18, 0.12, "训练集 embedding 库\n`encoder/embeddings`", fc="#DCFCE7", ec="#15803D")
    draw_box(ax, 0.36, 0.20, 0.18, 0.12, "训练集真实标签\nlabel / outcome", fc="#E0F2FE", ec="#0369A1")

    draw_box(ax, 0.62, 0.44, 0.18, 0.12, "余弦相似度检索\n在训练集里找 top-k", fc="#EDE9FE", ec="#6D28D9")
    draw_arrow(ax, (0.26, 0.50), (0.62, 0.50))
    draw_arrow(ax, (0.54, 0.50), (0.62, 0.50))

    draw_box(ax, 0.62, 0.18, 0.18, 0.14, "取回参考样本\n参考摘要 + 真实 outcome", fc="#EDE9FE", ec="#6D28D9")
    draw_arrow(ax, (0.71, 0.44), (0.71, 0.32))
    draw_arrow(ax, (0.54, 0.26), (0.62, 0.26))
    draw_arrow(ax, (0.45, 0.68), (0.69, 0.32))

    draw_box(ax, 0.83, 0.30, 0.14, 0.24, "组装 Prompt\n\n1. k 个参考摘要\n2. 每个参考的 outcome\n3. 当前摘要\n4. 让 GPT-4 输出事件标签", fc="#FCE7F3", ec="#BE185D")
    draw_arrow(ax, (0.80, 0.25), (0.83, 0.36))
    draw_arrow(ax, (0.26, 0.74), (0.83, 0.48))

    draw_box(ax, 0.84, 0.08, 0.12, 0.12, "GPT-4\n输出预测", fc="#FCE7F3", ec="#BE185D")
    draw_arrow(ax, (0.90, 0.30), (0.90, 0.20))

    fig.savefig(OUTPUT_DIR / "timecap_core_loop_cn.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def render_weather():
    fig, ax = setup_figure((18, 10))
    add_title(
        ax,
        "TimeCAP 天气任务流程图",
        "对应 dataset/weather 下的实际 notebook 与文件",
    )

    draw_box(ax, 0.05, 0.72, 0.24, 0.15, "输入文件\n`indices.pkl`\n`dates.pkl`\n`time_series_<city>.pkl`\n`rain_<city>.pkl`", fc="#E0F2FE", ec="#0369A1")
    draw_box(ax, 0.35, 0.72, 0.20, 0.15, "按索引取 24 小时历史窗口\n预测未来 24 小时是否下雨", fc="#E0F2FE", ec="#0369A1")
    draw_arrow(ax, (0.29, 0.80), (0.35, 0.80))

    draw_box(ax, 0.61, 0.76, 0.16, 0.10, "`gpt_contextualize.ipynb`", fc="#FEF3C7", ec="#B45309")
    draw_box(ax, 0.81, 0.76, 0.14, 0.10, "`gpt_summary/<city>_<i>.txt`", fc="#FEF3C7", ec="#B45309")
    draw_arrow(ax, (0.55, 0.81), (0.61, 0.81))
    draw_arrow(ax, (0.77, 0.81), (0.81, 0.81))

    draw_box(ax, 0.07, 0.42, 0.19, 0.12, "`gpt_predict_time.ipynb`\nGPT-4 直接读数值窗口", fc="#FCE7F3", ec="#BE185D")
    draw_box(ax, 0.07, 0.22, 0.19, 0.10, "输出\n`gpt_predict/<city>_<i>.txt`", fc="#FCE7F3", ec="#BE185D")
    draw_arrow(ax, (0.44, 0.72), (0.17, 0.54))
    draw_arrow(ax, (0.17, 0.42), (0.17, 0.32))

    draw_box(ax, 0.39, 0.42, 0.19, 0.12, "`gpt_predict_text.ipynb`\nGPT-4 只读摘要文本\nTimeCP", fc="#FCE7F3", ec="#BE185D")
    draw_box(ax, 0.39, 0.22, 0.19, 0.10, "输出\n`gpt_predict_text/<city>_<i>.txt`", fc="#FCE7F3", ec="#BE185D")
    draw_arrow(ax, (0.88, 0.76), (0.49, 0.54))
    draw_arrow(ax, (0.49, 0.42), (0.49, 0.32))

    draw_box(ax, 0.67, 0.48, 0.22, 0.12, "Encoder 训练后输出\n`encoder/embeddings/weather_<city>.pkl`", fc="#DCFCE7", ec="#15803D")
    draw_box(ax, 0.66, 0.24, 0.24, 0.14, "`gpt_predict_in-context.ipynb`\nembedding 检索 top-k 训练样本\n再做 in-context prediction\nTimeCAP", fc="#EDE9FE", ec="#6D28D9")
    draw_box(ax, 0.66, 0.05, 0.24, 0.10, "输出\n`gpt_predict_in-context/<city>_k{k}_{i}_ref.txt`", fc="#EDE9FE", ec="#6D28D9")
    draw_arrow(ax, (0.78, 0.48), (0.78, 0.38))
    draw_arrow(ax, (0.88, 0.76), (0.74, 0.38))
    draw_arrow(ax, (0.44, 0.72), (0.70, 0.38))
    draw_arrow(ax, (0.78, 0.24), (0.78, 0.15))

    draw_box(ax, 0.92, 0.28, 0.07, 0.18, "天气任务细节\n\n参考样本 outcome\n在代码里用\n`rains[_j+1]`\n因为目标是\n下一天是否下雨", fc="#FFF7ED", ec="#C2410C", size=11)

    fig.savefig(OUTPUT_DIR / "timecap_weather_cn.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    render_overview()
    render_core_loop()
    render_weather()
    print(f"Saved PNG files to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
