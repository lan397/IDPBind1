import argparse
import glob
import json
import os
import time
import urllib.request
from collections import Counter

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)


def _safe_import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        return None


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


def _safe_import_pandas():
    try:
        import pandas as pd

        return pd
    except Exception:
        return None


def _format_int(n):
    return f"{int(n):,}"


def _contains_cjk(s):
    for ch in str(s):
        code = ord(ch)
        if 0x4E00 <= code <= 0x9FFF:
            return True
    return False


def _pdb_ids_from_idr_dir(idr_dir):
    ids = []
    for path in sorted(glob.glob(os.path.join(idr_dir, "*.json"))):
        ids.append(os.path.splitext(os.path.basename(path))[0].upper())
    return ids


def _method_from_str(method_str):
    if not method_str:
        return "Unknown"
    s = str(method_str).strip().upper().replace("_", " ")
    if "X-RAY" in s:
        return "X-ray"
    if "ELECTRON MICROSCOPY" in s or "CRYO" in s:
        return "Cryo-EM"
    if "NMR" in s:
        return "NMR"
    if "NEUTRON" in s:
        return "Neutron"
    return "Other"


def _load_cache(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def _save_cache(path, cache):
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(cache, f, indent=2, sort_keys=True)


def _graphql_fetch_entries(entry_ids, timeout_s=60):
    query = (
        "query($ids:[String!]!){ "
        "entries(entry_ids:$ids){ "
        "rcsb_id "
        "exptl { method } "
        "rcsb_entry_info { "
        "resolution_combined "
        "deposited_polymer_entity_instance_count "
        "polymer_entity_count "
        "polymer_entity_count_protein "
        "} "
        "} "
        "}"
    )
    body = json.dumps({"query": query, "variables": {"ids": entry_ids}}).encode("utf-8")
    req = urllib.request.Request(
        "https://data.rcsb.org/graphql",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        payload = json.load(r)

    out = {}
    for item in (payload.get("data", {}) or {}).get("entries", []) or []:
        pdb_id = item.get("rcsb_id")
        exptl = item.get("exptl") or []
        method = None
        if exptl and isinstance(exptl, list):
            method = (exptl[0] or {}).get("method")
        entry_info = item.get("rcsb_entry_info") or {}
        res_combined = entry_info.get("resolution_combined")
        resolution = None
        if isinstance(res_combined, list) and res_combined:
            resolution = res_combined[0]
        out[pdb_id] = {
            "method": method,
            "resolution": resolution,
            "deposited_polymer_entity_instance_count": entry_info.get("deposited_polymer_entity_instance_count"),
            "polymer_entity_count": entry_info.get("polymer_entity_count"),
            "polymer_entity_count_protein": entry_info.get("polymer_entity_count_protein"),
        }
    return out


def _get_rcsb_metadata(entry_ids, cache_path, chunk_size=100, sleep_s=0.2, max_retries=3):
    cache = _load_cache(cache_path)
    missing = [eid for eid in entry_ids if eid not in cache]
    for i in range(0, len(missing), chunk_size):
        chunk = missing[i : i + chunk_size]
        for attempt in range(max_retries):
            try:
                resp = _graphql_fetch_entries(chunk)
                cache.update(resp)
                _save_cache(cache_path, cache)
                break
            except Exception:
                if attempt == max_retries - 1:
                    for eid in chunk:
                        cache.setdefault(eid, {"method": None, "resolution": None})
                    _save_cache(cache_path, cache)
                time.sleep(1.0 + attempt)
        time.sleep(sleep_s)
    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before_idr_dir", default="./dataset_backup/IDR_PDBs")
    parser.add_argument("--after_idr_dir", default="./dataset_filter/IDR_PDBs")
    parser.add_argument(
        "--output_dir",
        default="./data/data_process/pre_submit/visualization/figures",
    )
    parser.add_argument(
        "--cache_json",
        default="./data/data_process/pre_submit/visualization/outputs/rcsb_entry_cache.json",
    )
    parser.add_argument("--font_cn", default=None)
    parser.add_argument("--font_en", default=None)
    args = parser.parse_args()

    plt = _safe_import_matplotlib()
    if plt is None:
        raise RuntimeError("Missing dependency: matplotlib")

    FontProperties = _safe_import_fontprops()
    font_manager = _safe_import_font_manager()
    fp_cn = None
    fp_num = None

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

    before_ids = _pdb_ids_from_idr_dir(os.path.abspath(args.before_idr_dir))
    after_ids = _pdb_ids_from_idr_dir(os.path.abspath(args.after_idr_dir))

    meta = _get_rcsb_metadata(sorted(set(before_ids + after_ids)), os.path.abspath(args.cache_json))

    def res_list(ids):
        out = []
        for eid in ids:
            m = meta.get(eid, {})
            r = m.get("resolution")
            try:
                if r is None:
                    continue
                out.append(float(r))
            except Exception:
                continue
        arr = np.array(out, dtype=float)
        return arr[np.isfinite(arr)]

    def method_list(ids):
        out = []
        for eid in ids:
            m = meta.get(eid, {})
            out.append(_method_from_str(m.get("method")))
        return out

    res_before = res_list(before_ids)
    res_after = res_list(after_ids)
    methods_before = method_list(before_ids)
    methods_after = method_list(after_ids)

    def num_field(ids, key):
        out = []
        for eid in ids:
            v = (meta.get(eid) or {}).get(key)
            try:
                if v is None:
                    continue
                out.append(float(v))
            except Exception:
                continue
        arr = np.array(out, dtype=float)
        return arr[np.isfinite(arr)]

    npoly_before = num_field(before_ids, "deposited_polymer_entity_instance_count")
    npoly_after = num_field(after_ids, "deposited_polymer_entity_instance_count")
    nprot_before = num_field(before_ids, "polymer_entity_count_protein")
    nprot_after = num_field(after_ids, "polymer_entity_count_protein")

    blue_before = "#9DC3E6"
    blue_after = "#1F4E79"
    blue_mid = "#4F81BD"

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    def style_axes(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            if fp_num and not _contains_cjk(tick.get_text()):
                tick.set_fontproperties(fp_num)
            tick.set_fontsize(12)

    bins_res = np.linspace(0.0, max(5.0, float(np.nanmax(res_before) if res_before.size else 5.0)), 26)
    ax1.hist(res_before, bins=bins_res, alpha=0.45, color=blue_before, label=f"筛选前 (n={_format_int(len(res_before))})")
    ax1.hist(res_after, bins=bins_res, alpha=0.65, color=blue_after, label=f"筛选后 (n={_format_int(len(res_after))})")
    ax1.set_title("分辨率分布 (Å)", fontproperties=fp_cn, fontsize=18)
    ax1.set_xlabel("Resolution (Å)", fontproperties=fp_num, fontsize=14)
    ax1.set_ylabel("Count", fontproperties=fp_num, fontsize=14)
    ax1.legend(frameon=False, prop=fp_cn, fontsize=12)
    style_axes(ax1)

    def bins_int(data_before, data_after):
        mx = int(max(np.nanmax(data_before) if data_before.size else 0, np.nanmax(data_after) if data_after.size else 0, 1))
        mx = min(mx, 200)
        return np.arange(0, mx + 2) - 0.5

    bins_nprot = bins_int(nprot_before, nprot_after)
    ax2.hist(nprot_before, bins=bins_nprot, alpha=0.45, color=blue_before, label=f"筛选前 (n={_format_int(len(nprot_before))})")
    ax2.hist(nprot_after, bins=bins_nprot, alpha=0.65, color=blue_after, label=f"筛选后 (n={_format_int(len(nprot_after))})")
    ax2.set_title("复合物规模：蛋白实体数（polymer_entity_count_protein）", fontproperties=fp_cn, fontsize=18)
    ax2.set_xlabel("n_prot", fontproperties=fp_num, fontsize=14)
    ax2.set_ylabel("Count", fontproperties=fp_num, fontsize=14)
    ax2.legend(frameon=False, prop=fp_cn, fontsize=12)
    style_axes(ax2)

    bins_npoly = bins_int(npoly_before, npoly_after)
    ax3.hist(npoly_before, bins=bins_npoly, alpha=0.45, color=blue_before, label=f"筛选前 (n={_format_int(len(npoly_before))})")
    ax3.hist(npoly_after, bins=bins_npoly, alpha=0.65, color=blue_after, label=f"筛选后 (n={_format_int(len(npoly_after))})")
    ax3.set_title("复合物规模：聚合物链数（deposited_polymer_entity_instance_count）", fontproperties=fp_cn, fontsize=18)
    ax3.set_xlabel("num_polymer_pn_units", fontproperties=fp_num, fontsize=14)
    ax3.set_ylabel("Count", fontproperties=fp_num, fontsize=14)
    ax3.legend(frameon=False, prop=fp_cn, fontsize=12)
    style_axes(ax3)

    methods = ["X-ray", "Cryo-EM", "NMR", "Neutron", "Other", "Unknown"]
    c_before = Counter(methods_before)
    c_after = Counter(methods_after)
    x = np.array([0, 1])
    bottoms = np.zeros_like(x, dtype=float)
    palette = {
        "X-ray": blue_after,
        "Cryo-EM": blue_mid,
        "NMR": "#A6A6A6",
        "Neutron": "#7F7F7F",
        "Other": "#BFBFBF",
        "Unknown": "#D9D9D9",
    }
    for m in methods:
        vals = np.array([c_before.get(m, 0), c_after.get(m, 0)], dtype=float)
        ax4.bar(x, vals, bottom=bottoms, color=palette.get(m, "#cccccc"), edgecolor="#1b1b1b", linewidth=0.5, label=m)
        bottoms += vals
    ax4.set_xticks(x)
    ax4.set_xticklabels(["筛选前", "筛选后"], fontproperties=fp_cn, fontsize=14)
    ax4.set_title("实验方法分布（堆叠）", fontproperties=fp_cn, fontsize=18)
    ax4.set_ylabel("Count", fontproperties=fp_num, fontsize=14)
    ax4.legend(frameon=False, ncol=3, prop=fp_num, fontsize=11)
    style_axes(ax4)

    fig.suptitle(
        "质量指标分布对比（Before / After）",
        fontproperties=fp_cn,
        fontsize=22,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    os.makedirs(os.path.abspath(args.output_dir), exist_ok=True)
    out_png = os.path.join(os.path.abspath(args.output_dir), "quality_before_after.png")
    out_pdf = os.path.join(os.path.abspath(args.output_dir), "quality_before_after.pdf")
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)

    print(out_png)
    print(out_pdf)
    print(f"before_pdb={len(before_ids)} after_pdb={len(after_ids)}")
    print(f"resolution_before_n={len(res_before)} resolution_after_n={len(res_after)}")


if __name__ == "__main__":
    main()
