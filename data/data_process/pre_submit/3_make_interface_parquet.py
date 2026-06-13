import argparse
import glob
import json
import os
import shutil

import pandas as pd
from atomworks.io.utils.io_utils import get_structure, read_any


def load_idr_record(path):
    with open(path, "r") as f:
        data = json.load(f)
    pdb_id = next(iter(data["entry"].keys()))
    record = data["entry"][pdb_id]
    return pdb_id, record


def load_atom_array(cif_path):
    cif_file = read_any(cif_path)
    atom_array = get_structure(cif_file, include_bonds=True, extra_fields="all")
    return atom_array


def get_iid_annotation(atom_array):
    categories = set(atom_array.get_annotation_categories())
    if "pn_unit_iid" in categories:
        return atom_array.pn_unit_iid
    if "chain_iid" in categories:
        return atom_array.chain_iid
    return atom_array.chain_id


def build_chain_iid_map(atom_array):
    chain_ids = atom_array.chain_id
    iids = get_iid_annotation(atom_array)
    chain_to_iid = {}
    for chain_id, iid in zip(chain_ids, iids):
        if chain_id not in chain_to_iid:
            chain_to_iid[chain_id] = str(iid)
    return chain_to_iid, sorted(set(map(str, iids)))


def build_rows(
    pdb_id,
    record,
    chain_to_iid,
    all_iids,
    assembly_id,
    deposition_date,
    resolution,
    method,
    cluster,
):
    prot1_chains = sorted(set(record.get("prot1", {}).get("Asym ID", [])))
    prot2_chains = sorted(set(record.get("prot2", {}).get("Asym ID", [])))
    rows = []
    def sanitize_example_token(value):
        return str(value).replace("_", "-")

    def build_example_id(pdb_id, assembly_id, pn_unit_1_iid, pn_unit_2_iid):
        datasets = ["interface"]
        query_pn_unit_iids = [
            sanitize_example_token(pn_unit_1_iid),
            sanitize_example_token(pn_unit_2_iid),
        ]
        return f"{{['interface']}}{{{pdb_id}}}{{{assembly_id}}}{{{query_pn_unit_iids}}}"
    for chain1 in prot1_chains:
        if chain1 not in chain_to_iid:
            continue
        for chain2 in prot2_chains:
            if chain2 not in chain_to_iid:
                continue
            pn_unit_1_iid = chain_to_iid[chain1]
            pn_unit_2_iid = chain_to_iid[chain2]
            example_id = build_example_id(pdb_id, assembly_id, pn_unit_1_iid, pn_unit_2_iid)
            rows.append(
                {
                    "example_id": example_id,
                    "pdb_id": pdb_id,
                    "assembly_id": assembly_id,
                    "deposition_date": deposition_date,
                    "resolution": resolution,
                    "num_polymer_pn_units": len(all_iids),
                    "method": method,
                    "cluster": cluster,
                    "n_prot": len(all_iids),
                    "n_nuc": 0,
                    "n_ligand": 0,
                    "n_peptide": 0,
                    "pn_unit_1_iid": pn_unit_1_iid,
                    "pn_unit_2_iid": pn_unit_2_iid,
                    "pn_unit_1_non_polymer_res_names": "",
                    "pn_unit_2_non_polymer_res_names": "",
                    "is_inter_molecule": True,
                    "all_pn_unit_iids_after_processing": json.dumps(all_iids),
                    "involves_loi": True,
                }
            )
    return rows


def copy_dataset(input_dir, output_dir):
    for sub in ["IDR_PDBs", "Combined_PDBs", "Mapped_PDBs"]:
        src_dir = os.path.join(input_dir, sub)
        dst_dir = os.path.join(output_dir, sub)
        os.makedirs(dst_dir, exist_ok=True)
        for path in glob.glob(os.path.join(src_dir, "*")):
            shutil.copy2(path, os.path.join(dst_dir, os.path.basename(path)))

    for name in ["Uniprot_seq.json", "Disobind_Uniprot_seq.json"]:
        src = os.path.join(input_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_dir, name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="./dataset_filter")
    parser.add_argument("--output_dir", default="./dataset")
    parser.add_argument("--assembly_id", default="1")
    parser.add_argument("--deposition_date", default="2000-01-01")
    parser.add_argument("--resolution", type=float, default=2.5)
    parser.add_argument("--method", default="X-RAY_DIFFRACTION")
    parser.add_argument("--cluster", default="idp_binder")
    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)
    copy_dataset(input_dir, output_dir)

    idr_dir = os.path.join(output_dir, "IDR_PDBs")
    cif_dir = os.path.join(output_dir, "Combined_PDBs")
    rows = []

    for path in sorted(glob.glob(os.path.join(idr_dir, "*.json"))):
        pdb_id, record = load_idr_record(path)
        cif_path = os.path.join(cif_dir, f"{pdb_id}.cif")
        if not os.path.exists(cif_path):
            continue
        atom_array = load_atom_array(cif_path)
        chain_to_iid, all_iids = build_chain_iid_map(atom_array)
        rows.extend(
            build_rows(
                pdb_id,
                record,
                chain_to_iid,
                all_iids,
                args.assembly_id,
                args.deposition_date,
                args.resolution,
                args.method,
                args.cluster,
            )
        )

    os.makedirs(output_dir, exist_ok=True)
    output_parquet = os.path.join(output_dir, "interfaces_df_train.parquet")
    df = pd.DataFrame(rows)
    df.to_parquet(output_parquet, index=False)
    print(output_parquet)


if __name__ == "__main__":
    main()
