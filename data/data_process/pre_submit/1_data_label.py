import json, os, glob

base = os.environ.get("DATASET_BASE", "./dataset_backup")
output = os.environ.get("OUTPUT_JSON", "./dataset_filter/data_label.json")
idr_dir = os.path.join(base, "IDR_PDBs")
idr_files = sorted(glob.glob(os.path.join(idr_dir, "*.json")))

cats = {
    "both_non_empty": [],
    "only_prot1": [],
    "only_prot2": [],
    "both_empty": [],
    "both_non_empty_overlap": [],
    "both_non_empty_no_overlap": [],
    "both_non_empty_no_overlap_prot2_single_chain": [],
    "both_non_empty_no_overlap_prot2_single_chain_prot1_single_chain": []
}

for path in idr_files:
    with open(path) as f:
        data = json.load(f)
    entry = list(data["entry"].values())[0]
    pdb_id = list(data["entry"].keys())[0]
    p1 = set(entry.get("prot1", {}).get("Asym ID", []))
    p2 = set(entry.get("prot2", {}).get("Asym ID", []))

    if not p1 and not p2:
        cats["both_empty"].append(pdb_id)
        continue

    if p1 and p2:
        cats["both_non_empty"].append(pdb_id)
        if p1 & p2:
            cats["both_non_empty_overlap"].append(pdb_id)
        else:
            cats["both_non_empty_no_overlap"].append(pdb_id)
            if len(p2) == 1:
                cats["both_non_empty_no_overlap_prot2_single_chain"].append(pdb_id)
                if len(p1) == 1:
                    cats["both_non_empty_no_overlap_prot2_single_chain_prot1_single_chain"].append(pdb_id)
    elif p1:
        cats["only_prot1"].append(pdb_id)
    else:
        cats["only_prot2"].append(pdb_id)

os.makedirs(os.path.dirname(output), exist_ok=True)
with open(output, "w") as f:
    json.dump(cats, f, indent=2, sort_keys=True)
print(output)
