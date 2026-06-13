import argparse
import glob
import json
import os
import shutil


FIELDS = ["Asym ID", "Auth Asym ID", "Uniprot ID", "Uniprot positions", "PDB positions"]


def load_entry(path):
    with open(path, "r") as f:
        data = json.load(f)
    pdb_id = next(iter(data["entry"].keys()))
    record = data["entry"][pdb_id]
    logs = data.get("logs", {})
    return pdb_id, record, logs


def move_overlap_to_prot1(record):
    prot1 = record.get("prot1", {})
    prot2 = record.get("prot2", {})
    p1_asym = prot1.get("Asym ID", [])
    p2_asym = prot2.get("Asym ID", [])
    overlap = set(p1_asym) & set(p2_asym)
    if not overlap:
        return record, overlap

    keep_idx = [i for i, a in enumerate(p2_asym) if a not in overlap]
    move_idx = [i for i, a in enumerate(p2_asym) if a in overlap]

    for field in FIELDS:
        prot1[field].extend([prot2[field][i] for i in move_idx])
        prot2[field] = [prot2[field][i] for i in keep_idx]

    record["prot1"] = prot1
    record["prot2"] = prot2
    return record, overlap


def count_unique_chains(record, key):
    return len(set(record.get(key, {}).get("Asym ID", [])))


def is_non_empty(record, key):
    return len(record.get(key, {}).get("Asym ID", [])) > 0


def ensure_dirs(base_dir):
    for sub in ["IDR_PDBs", "Combined_PDBs", "Mapped_PDBs"]:
        os.makedirs(os.path.join(base_dir, sub), exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="./dataset_backup")
    parser.add_argument("--output_dir", default="./dataset_filter")
    parser.add_argument(
        "--overlap_policy",
        choices=["skip", "move_to_prot1"],
        default="skip",
    )
    parser.add_argument(
        "--require_single_chain_binder",
        type=int,
        choices=[0, 1],
        default=1,
    )
    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)
    idr_dir = os.path.join(input_dir, "IDR_PDBs")
    combined_dir = os.path.join(input_dir, "Combined_PDBs")
    mapped_dir = os.path.join(input_dir, "Mapped_PDBs")

    ensure_dirs(output_dir)

    selected = []
    skipped = []
    overlap_moved = []
    overlap_detected = []

    for path in sorted(glob.glob(os.path.join(idr_dir, "*.json"))):
        pdb_id, record, logs = load_entry(path)

        if not is_non_empty(record, "prot1") or not is_non_empty(record, "prot2"):
            skipped.append({"pdb_id": pdb_id, "reason": "missing_prot1_or_prot2"})
            continue

        overlap = set(record.get("prot1", {}).get("Asym ID", [])) & set(
            record.get("prot2", {}).get("Asym ID", [])
        )
        if overlap:
            overlap_detected.append({"pdb_id": pdb_id, "overlap_chains": sorted(overlap)})
            if args.overlap_policy == "skip":
                skipped.append({"pdb_id": pdb_id, "reason": "overlap_detected"})
                continue
            record, overlap = move_overlap_to_prot1(record)
            overlap_moved.append({"pdb_id": pdb_id, "moved_chains": sorted(overlap)})

        if not is_non_empty(record, "prot1") or not is_non_empty(record, "prot2"):
            skipped.append({"pdb_id": pdb_id, "reason": "prot2_empty_after_overlap_merge"})
            continue

        if count_unique_chains(record, "prot1") == 0 or count_unique_chains(record, "prot2") == 0:
            skipped.append({"pdb_id": pdb_id, "reason": "empty_chain_set"})
            continue

        if set(record["prot1"]["Asym ID"]) & set(record["prot2"]["Asym ID"]):
            skipped.append({"pdb_id": pdb_id, "reason": "overlap_remaining"})
            continue

        if args.require_single_chain_binder and count_unique_chains(record, "prot2") != 1:
            skipped.append({"pdb_id": pdb_id, "reason": "binder_not_single_chain"})
            continue

        out_json_path = os.path.join(output_dir, "IDR_PDBs", f"{pdb_id}.json")
        with open(out_json_path, "w") as f:
            json.dump({"entry": {pdb_id: record}, "logs": logs}, f)

        cif_src = os.path.join(combined_dir, f"{pdb_id}.cif")
        tsv_src = os.path.join(mapped_dir, f"{pdb_id}.tsv")
        if os.path.exists(cif_src):
            shutil.copy2(cif_src, os.path.join(output_dir, "Combined_PDBs", f"{pdb_id}.cif"))
        if os.path.exists(tsv_src):
            shutil.copy2(tsv_src, os.path.join(output_dir, "Mapped_PDBs", f"{pdb_id}.tsv"))

        selected.append(pdb_id)

    for name in ["Uniprot_seq.json", "Disobind_Uniprot_seq.json"]:
        src = os.path.join(input_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_dir, name))

    summary = {
        "input_dir": input_dir,
        "output_dir": output_dir,
        "overlap_policy": args.overlap_policy,
        "require_single_chain_binder": bool(args.require_single_chain_binder),
        "total_entries": len(glob.glob(os.path.join(idr_dir, "*.json"))),
        "selected_count": len(selected),
        "skipped_count": len(skipped),
        "selected_pdb_ids": selected,
        "skipped": skipped,
        "skipped_reason_counts": {
            reason: sum(1 for item in skipped if item["reason"] == reason)
            for reason in sorted({item["reason"] for item in skipped})
        },
        "overlap_detected_count": len(overlap_detected),
        "overlap_moved_count": len(overlap_moved),
        "overlap_detected": overlap_detected,
        "overlap_moved": overlap_moved,
    }
    with open(os.path.join(output_dir, "filter_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
