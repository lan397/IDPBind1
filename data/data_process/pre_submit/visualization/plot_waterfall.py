import argparse
import json
import os
from collections import Counter

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)


def _safe_import_fontprops():
    try:
        from matplotlib.font_manager import FontProperties

        return FontProperties
    except Exception:
        return None


def _safe_import_font_manager():
    try:
        from matplotlib import font_manager

        return font_manager
    except Exception:
        return None


def _load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def _safe_import_pandas():
    try:
        import pandas as pd

        return pd
    except Exception:
        return None


def _safe_import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        return None


def _format_int(n):
    return f"{int(n):,}"


def _make_waterfall(
    values,
    labels,
    title,
    output_png,
    output_pdf=None,
    total_indices=None,
    blue_theme=True,
    annotate_final_total=True,
    fp_cn=None,
    fp_num=None,
    stage_total_annotations=None,
):
    plt = _safe_import_matplotlib()
    if plt is None:
        raise RuntimeError("Missing dependency: matplotlib")

    total_indices = set(total_indices or [])

    current = 0
    starts = []
    ends = []
    for i, v in enumerate(values):
        if i in total_indices:
            start = 0
            end = int(v)
            current = end
        else:
            start = current
            end = current + int(v)
            current = end
        starts.append(start)
        ends.append(end)

    xs = list(range(len(values)))
    if blue_theme:
        color_total = "#1F4E79"
        color_down = "#4F81BD"
        color_up = "#9DC3E6"
        color_neutral = "#A6A6A6"
    else:
        color_total = "#444444"
        color_down = "#d62728"
        color_up = "#2ca02c"
        color_neutral = "#7f7f7f"

    colors = []
    for i, v in enumerate(values):
        if i in total_indices:
            colors.append(color_total)
        elif v < 0:
            colors.append(color_down)
        elif v > 0:
            colors.append(color_up)
        else:
            colors.append(color_neutral)

    fig, ax = plt.subplots(figsize=(18, 7))

    heights = [abs(e - s) for s, e in zip(starts, ends)]
    bottoms = [min(s, e) for s, e in zip(starts, ends)]
    ax.bar(xs, heights, bottom=bottoms, color=colors, edgecolor="#1b1b1b", linewidth=0.8)

    for i, v in enumerate(values):
        if i in total_indices:
            continue
        if int(v) != 0:
            continue
        y = ends[i]
        ax.hlines(y, i - 0.32, i + 0.32, color="#0b2e4f" if blue_theme else "#111111", linewidth=3)

    for i in range(len(values) - 1):
        ax.plot([i + 0.43, i + 1 - 0.43], [ends[i], ends[i]], color="#2b2b2b", linewidth=1)

    FontProperties = _safe_import_fontprops()
    if fp_num is None and FontProperties:
        fp_num = FontProperties(family=["Times New Roman", "Times", "DejaVu Serif"]) 
    if fp_cn is None and FontProperties:
        fp_cn = FontProperties(family=["SimSun", "Songti SC", "STSong", "Noto Serif CJK SC", "DejaVu Sans"]) 

    value_range = max(ends) - min(ends) if ends else 1
    offset = max(6.0, value_range * 0.015)

    last_idx = len(values) - 1
    for i, v in enumerate(values):
        if i in total_indices:
            continue
        v = int(v)
        if v > 0:
            continue

        y = min(starts[i], ends[i])
        if v < 0:
            ax.text(
                i,
                y - offset,
                _format_int(v),
                ha="center",
                va="top",
                fontsize=16,
                color="#0b2e4f" if blue_theme else "#111111",
                fontproperties=fp_num,
            )
        else:
            ax.text(
                i,
                y - offset,
                "-0",
                ha="center",
                va="top",
                fontsize=16,
                color="#0b2e4f" if blue_theme else "#111111",
                fontproperties=fp_num,
            )

    if annotate_final_total and last_idx in total_indices:
        ax.text(
            last_idx,
            ends[last_idx] + offset,
            _format_int(ends[last_idx]),
            ha="center",
            va="bottom",
            fontsize=30,
            color="#0b2e4f" if blue_theme else "#111111",
            fontproperties=fp_num,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85),
        )

    if stage_total_annotations:
        for idx, total_value in stage_total_annotations.items():
            if idx < 0 or idx >= len(values):
                continue
            y = ends[idx]
            ax.text(
                idx,
                y + offset,
                _format_int(total_value),
                ha="center",
                va="bottom",
                fontsize=18,
                color="#0b2e4f" if blue_theme else "#111111",
                fontproperties=fp_num,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.85),
            )

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=16, fontproperties=fp_cn)
    ax.set_ylabel("数量", fontsize=18, fontproperties=fp_cn)
    ax.set_title(title, fontsize=20, fontproperties=fp_cn)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for tick in ax.get_yticklabels():
        if fp_num:
            tick.set_fontproperties(fp_num)
        tick.set_fontsize(14)
    fig.tight_layout()

    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    fig.savefig(output_png, dpi=300)
    if output_pdf:
        fig.savefig(output_pdf)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--filter_summary",
        default="./dataset_filter/filter_summary.json",
        help="Path to dataset_filter/filter_summary.json",
    )
    parser.add_argument(
        "--parquet",
        default="./dataset/interfaces_df_train.parquet",
        help="Path to dataset/interfaces_df_train.parquet",
    )
    parser.add_argument(
        "--cif_dir",
        default="./dataset/Combined_PDBs",
        help="Path to dataset/Combined_PDBs",
    )
    parser.add_argument(
        "--output_dir",
        default="./data/data_process/pre_submit/visualization/figures",
        help="Output directory for figures",
    )
    parser.add_argument("--top_k", type=int, default=5, help="Top-K filter reasons to show")
    parser.add_argument("--iface_rows", type=int, default=None, help="Override: interfaces_df_train.parquet row count")
    parser.add_argument("--strict_rows", type=int, default=None, help="Override: interfaces_df_train_strict.parquet row count")
    parser.add_argument("--train_final_rows", type=int, default=None, help="Override: interfaces_df_train_final.parquet row count")
    parser.add_argument("--val_final_rows", type=int, default=None, help="Override: interfaces_df_val_final.parquet row count")
    parser.add_argument("--font_cn", default=None, help="Path to Chinese font file (e.g., SimSun .ttf/.ttc)")
    parser.add_argument("--font_en", default=None, help="Path to English/number font file (e.g., Times New Roman .ttf)")
    args = parser.parse_args()

    summary_path = os.path.abspath(args.filter_summary)
    parquet_path = os.path.abspath(args.parquet)
    cif_dir = os.path.abspath(args.cif_dir)
    output_dir = os.path.abspath(args.output_dir)

    summary = _load_json(summary_path)

    total_entries = int(summary.get("total_entries", 0))
    selected_count = int(summary.get("selected_count", 0))
    skipped_count = int(summary.get("skipped_count", 0))
    selected_pdb_ids = list(summary.get("selected_pdb_ids", []))
    skipped = list(summary.get("skipped", []))

    reason_map = {
        "missing_prot1_or_prot2": "缺失prot1/prot2",
        "binder_not_single_chain": "binder非单链",
        "prot2_empty_after_overlap_merge": "重叠合并后prot2为空",
        "prot1_empty_after_overlap_merge": "重叠合并后prot1为空",
    }

    reasons = [item.get("reason", "unknown") for item in skipped]
    reason_counter = Counter(reasons)
    top = reason_counter.most_common(args.top_k)
    top_total = sum(c for _, c in top)
    other_count = max(0, skipped_count - top_total)

    values = [total_entries]
    labels = ["原始数据\n(PDB条目)"]

    for reason, count in top:
        values.append(-int(count))
        labels.append(reason_map.get(reason, reason))

    if other_count:
        values.append(-int(other_count))
        labels.append("其他\n过滤原因")

    values.append(selected_count)
    labels.append("筛选后\n保留PDB")
    kept_pdb_idx = len(values) - 1

    stage_totals = {0: total_entries, kept_pdb_idx: selected_count}

    cif_count = None
    iface_pdb_count = None
    iface_rows = None
    strict_rows = None
    final_rows = None
    if selected_pdb_ids and os.path.isdir(cif_dir):
        have_cif = 0
        for pdb_id in selected_pdb_ids:
            if os.path.exists(os.path.join(cif_dir, f"{pdb_id}.cif")):
                have_cif += 1
        cif_count = have_cif

    pd = _safe_import_pandas()
    if pd is not None and os.path.exists(parquet_path):
        try:
            df = pd.read_parquet(parquet_path)
            if "pdb_id" in df.columns:
                iface_pdb_count = int(df["pdb_id"].nunique())
            iface_rows = int(len(df))
        except Exception:
            iface_pdb_count = None
            iface_rows = None

    if pd is not None:
        strict_path = os.path.join(os.path.dirname(parquet_path), "interfaces_df_train_strict.parquet")
        final_path = os.path.join(os.path.dirname(parquet_path), "interfaces_df_train_final.parquet")
        if os.path.exists(strict_path):
            try:
                strict_rows = int(len(pd.read_parquet(strict_path)))
            except Exception:
                strict_rows = None
        if os.path.exists(final_path):
            try:
                final_rows = int(len(pd.read_parquet(final_path)))
            except Exception:
                final_rows = None

    if args.iface_rows is not None:
        iface_rows = int(args.iface_rows)
    if args.strict_rows is not None:
        strict_rows = int(args.strict_rows)
    if args.train_final_rows is not None:
        final_rows = int(args.train_final_rows)

    if iface_rows is not None:
        values.append(int(iface_rows - selected_count))
        labels.append("链对组合\n生成样本")
        stage_totals[len(values) - 1] = int(iface_rows)

    if iface_rows is not None and strict_rows is not None:
        values.append(int(-(iface_rows - strict_rows)))
        labels.append("严格筛选\n(可训练)")
        values.append(int(strict_rows))
        labels.append("最终可训练\n样本对")

    if cif_count is not None:
        values.append(-(selected_count - cif_count))
        labels.append("结构缺失\n或下载失败")

    if cif_count is not None and iface_pdb_count is not None:
        values.append(-(cif_count - iface_pdb_count))
        labels.append("无界面\n或解析失败")
        values.append(0)
        labels.append(f"最终可用\nPDB={_format_int(iface_pdb_count)}")

    fp_cn = None
    fp_num = None
    FontProperties = _safe_import_fontprops()
    font_manager = _safe_import_font_manager()
    if FontProperties and args.font_cn and os.path.exists(args.font_cn):
        fp_cn = FontProperties(fname=os.path.abspath(args.font_cn))
        if font_manager:
            font_manager.fontManager.addfont(os.path.abspath(args.font_cn))
    if FontProperties and args.font_en and os.path.exists(args.font_en):
        fp_num = FontProperties(fname=os.path.abspath(args.font_en))
        if font_manager:
            font_manager.fontManager.addfont(os.path.abspath(args.font_en))

    script_dir = os.path.dirname(os.path.abspath(__file__))
    bundled_cn = os.path.join(script_dir, "assets", "fonts", "NotoSerifCJKsc-Regular.otf")
    if fp_cn is None and FontProperties and os.path.exists(bundled_cn):
        fp_cn = FontProperties(fname=bundled_cn)
        if font_manager:
            font_manager.fontManager.addfont(bundled_cn)

    if fp_num is None and FontProperties:
        fp_num = FontProperties(family=["Liberation Serif", "Nimbus Roman", "DejaVu Serif"]) 

    title = "数据预处理计数瀑布图（827 → 93）"
    out_png = os.path.join(output_dir, "waterfall_827_to_93.png")
    out_pdf = os.path.join(output_dir, "waterfall_827_to_93.pdf")
    total_indices = [0]
    if kept_pdb_idx is not None:
        total_indices.append(int(kept_pdb_idx))
    if values:
        total_indices.append(len(values) - 1)
    _make_waterfall(
        values,
        labels,
        title,
        out_png,
        out_pdf,
        total_indices=total_indices,
        blue_theme=True,
        annotate_final_total=True,
        fp_cn=fp_cn,
        fp_num=fp_num,
        stage_total_annotations=stage_totals,
    )

    print(out_png)
    print(out_pdf)


if __name__ == "__main__":
    main()
