import argparse
import glob
import gzip
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request

import biotite.structure as struc
import numpy as np
import pandas as pd
from atomworks import parse


BACKBONE_ATOMS = {"N", "CA", "C", "O"}


def load_idr_record(path):
    with open(path, "r") as f:
        data = json.load(f)
    pdb_id = next(iter(data["entry"].keys()))
    record = data["entry"][pdb_id]
    return pdb_id, record


def download_mmcif(pdb_id, dest_path):
    url = f"https://files.rcsb.org/download/{pdb_id}.cif"
    try:
        with urllib.request.urlopen(url) as response:
            content = response.read()
        with open(dest_path, "wb") as f:
            f.write(content)
        return True
    except (urllib.error.HTTPError, urllib.error.URLError):
        pass

    url_gz = f"https://files.rcsb.org/download/{pdb_id}.cif.gz"
    try:
        with urllib.request.urlopen(url_gz) as response:
            content = response.read()
        decompressed = gzip.decompress(content)
        with open(dest_path, "wb") as f:
            f.write(decompressed)
        return True
    except (urllib.error.HTTPError, urllib.error.URLError):
        return False


def copy_dataset(input_dir, output_dir):
    for sub in ["IDR_PDBs", "Combined_PDBs", "Mapped_PDBs"]:
        src_dir = os.path.join(input_dir, sub)
        dst_dir = os.path.join(output_dir, sub)
        os.makedirs(dst_dir, exist_ok=True)
        for path in glob.glob(os.path.join(src_dir, "*")):
            dst_path = os.path.join(dst_dir, os.path.basename(path))
            if os.path.abspath(path) != os.path.abspath(dst_path):
                shutil.copy2(path, dst_path)

    for name in ["Uniprot_seq.json", "Disobind_Uniprot_seq.json"]:
        src = os.path.join(input_dir, name)
        dst = os.path.join(output_dir, name)
        if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy2(src, dst)


def load_json_if_exists(path):
    if path and os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def load_uniprot_sequence_map(input_dir, output_dir, explicit_seq_json=None, explicit_disobind_json=None):
    seq_map = {}
    for path in [
        explicit_seq_json,
        os.path.join(output_dir, "Uniprot_seq.json"),
        os.path.join(input_dir, "Uniprot_seq.json"),
    ]:
        seq_map.update(load_json_if_exists(path))
    for path in [
        explicit_disobind_json,
        os.path.join(output_dir, "Disobind_Uniprot_seq.json"),
        os.path.join(input_dir, "Disobind_Uniprot_seq.json"),
    ]:
        for key, value in load_json_if_exists(path).items():
            seq_map.setdefault(key, value)
    return seq_map


def build_chain_uniprot_mapping(record, prot_key, chain_id):
    prot = record.get(prot_key, {})
    asym_ids = prot.get("Asym ID", [])
    uniprot_ids = prot.get("Uniprot ID", [])
    uniprot_positions = prot.get("Uniprot positions", [])
    pdb_positions = prot.get("PDB positions", [])
    residue_to_uniprot = {}
    chain_uniprot_ids = []
    for asym, uniprot_id, uni_pos_list, pdb_pos_list in zip(
        asym_ids, uniprot_ids, uniprot_positions, pdb_positions
    ):
        if asym != chain_id:
            continue
        if uniprot_id:
            chain_uniprot_ids.append(str(uniprot_id))
        for uni_pos, pdb_pos in zip(uni_pos_list, pdb_pos_list):
            residue_to_uniprot[f"{chain_id}{int(pdb_pos)}"] = (str(uniprot_id), int(uni_pos))
    primary_uniprot_id = chain_uniprot_ids[0] if chain_uniprot_ids else None
    return residue_to_uniprot, primary_uniprot_id


def parse_per_residue_scores(output_text):
    scores = {}
    for line in output_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if not tokens:
            continue
        try:
            idx = int(tokens[0])
        except ValueError:
            continue
        numeric_values = []
        for tok in tokens[1:]:
            try:
                numeric_values.append(float(tok))
            except ValueError:
                continue
        if numeric_values:
            scores[idx] = numeric_values[-1]
    return scores


def normalize_score_dict(score_dict):
    if not isinstance(score_dict, dict):
        return {}
    normalized = {}
    for key, value in score_dict.items():
        try:
            normalized[int(key)] = float(value)
        except (ValueError, TypeError):
            continue
    return normalized


def compute_anchor_peak_keys(residue_keys, residue_to_anchor_score, threshold):
    """Select sparse local maxima as anchor peaks instead of thresholding the whole IDR."""
    peaks = set()
    scores = [float(residue_to_anchor_score.get(key, 0.0)) for key in residue_keys]
    for idx, key in enumerate(residue_keys):
        score = scores[idx]
        if score < threshold:
            continue
        left = scores[idx - 1] if idx > 0 else float("-inf")
        right = scores[idx + 1] if idx + 1 < len(scores) else float("-inf")
        if score >= left and score >= right:
            peaks.add(key)

    if not peaks and scores:
        best_idx = int(np.argmax(scores))
        if scores[best_idx] >= threshold:
            peaks.add(residue_keys[best_idx])
    return peaks


def run_predictor(command_template, sequence, cache_path=None):
    if not command_template or not sequence:
        return None
    if cache_path and os.path.exists(cache_path):
        return normalize_score_dict(load_json_if_exists(cache_path))

    with tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False) as tmp:
        tmp.write(">query\n")
        tmp.write(sequence.strip() + "\n")
        fasta_path = tmp.name
    try:
        if "{input_fasta}" in command_template:
            command = command_template.format(input_fasta=fasta_path)
            command_tokens = shlex.split(command)
        else:
            command_tokens = shlex.split(command_template) + [fasta_path]
        result = subprocess.run(
            command_tokens,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return None
        scores = parse_per_residue_scores(result.stdout)
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump(scores, f, ensure_ascii=False)
        return normalize_score_dict(scores)
    finally:
        if os.path.exists(fasta_path):
            os.remove(fasta_path)


def get_bioinf_predictions(uniprot_id, sequence, bioinf_context):
    if not bioinf_context or not uniprot_id or not sequence:
        return {}
    cache_dir = bioinf_context.get("cache_dir")
    predictions = {}
    for tool_name, command_template in bioinf_context.get("commands", {}).items():
        cache_path = None
        if cache_dir:
            cache_path = os.path.join(cache_dir, f"{tool_name}_{uniprot_id}.json")
        scores = run_predictor(command_template, sequence, cache_path=cache_path)
        if scores:
            predictions[tool_name] = scores
    return predictions


def load_parsed_structure(cif_path):
    return parse(
        cif_path,
        build_assembly=None,
        add_missing_atoms=False, # [V8 FIX] 严格关闭假坐标补全，只保留真实解析的坐标
        add_id_and_entity_annotations=True,
        remove_waters=True,
        keep_cif_block=True,
    )


def normalize_scalar(value):
    if value is None:
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def normalize_chain_info(chain_info):
    return {str(key): value for key, value in chain_info.items()}


def normalize_assemblies(assemblies):
    return {str(key): value for key, value in assemblies.items()}


def build_chain_iid_map(atom_array):
    categories = set(atom_array.get_annotation_categories())
    if "chain_iid" in categories:
        chain_ids = atom_array.chain_id
        chain_iids = atom_array.chain_iid
        chain_to_iid = {}
        for chain_id, iid in zip(chain_ids, chain_iids):
            if chain_id not in chain_to_iid:
                chain_to_iid[chain_id] = str(iid)
        all_iids = sorted(set(map(str, chain_iids)))
        return chain_to_iid, all_iids

    chain_ids = atom_array.chain_id
    chain_to_iid = {}
    for chain_id in chain_ids:
        if chain_id not in chain_to_iid:
            chain_to_iid[chain_id] = str(chain_id)
    all_iids = sorted(chain_to_iid.values())
    return chain_to_iid, all_iids


def chain_has_backbone(chain_array):
    if len(chain_array) == 0:
        return False
    res_starts = struc.get_residue_starts(chain_array)
    for idx, start in enumerate(res_starts):
        end = res_starts[idx + 1] if idx + 1 < len(res_starts) else len(chain_array)
        names = set(chain_array.atom_name[start:end])
        if BACKBONE_ATOMS.issubset(names):
            return True
    return False


def chain_is_usable(atom_array, chain_id):
    mask = atom_array.chain_id == chain_id
    if not mask.any():
        return False
    chain_array = atom_array[mask]
    return chain_has_backbone(chain_array)


def canonical_ins_code(ins_code) -> str:
    ins_str = str(ins_code).strip() if ins_code is not None else ""
    return "" if ins_str in {"", "?", ".", "None"} else ins_str


def make_residue_tag(chain_id, res_id, ins_code="") -> str:
    return f"{chain_id}{int(res_id)}{canonical_ins_code(ins_code)}"


def get_residue_keys(atom_array):
    res_starts = struc.get_residue_starts(atom_array)
    keys = []
    for idx, start in enumerate(res_starts):
        chain_id = atom_array.chain_id[start]
        res_id = atom_array.res_id[start]
        ins_code = getattr(atom_array, "ins_code", None)
        ins_val = ins_code[start] if ins_code is not None else ""
        keys.append((chain_id, int(res_id), canonical_ins_code(ins_val)))
    return res_starts, keys


def get_backbone_complete_mask(atom_array):
    res_starts = struc.get_residue_starts(atom_array)
    if len(res_starts) == 0:
        return None
    keep_atom_mask = np.zeros(len(atom_array), dtype=bool)
    for idx, start in enumerate(res_starts):
        end = res_starts[idx + 1] if idx + 1 < len(res_starts) else len(atom_array)
        names = set(atom_array.atom_name[start:end])
        if BACKBONE_ATOMS.issubset(names):
            keep_atom_mask[start:end] = True
    return keep_atom_mask


def find_interface_residues(atom_array, prot1_chains, prot2_chains, distance_cutoff=8.0):
    res_starts, res_keys = get_residue_keys(atom_array)
    ca_mask = atom_array.atom_name == "CA"
    ca_atoms = atom_array[ca_mask]
    ca_coords = ca_atoms.coord
    ca_keys = []
    ca_chain = ca_atoms.chain_id
    ca_res_id = ca_atoms.res_id
    ca_ins = getattr(ca_atoms, "ins_code", None)
    for i in range(len(ca_atoms)):
        ca_keys.append(
            (
                ca_chain[i],
                int(ca_res_id[i]),
                canonical_ins_code(ca_ins[i] if ca_ins is not None else ""),
            )
        )

    p1_idx = [i for i, k in enumerate(ca_keys) if k[0] in prot1_chains]
    p2_idx = [i for i, k in enumerate(ca_keys) if k[0] in prot2_chains]
    if not p1_idx or not p2_idx:
        return set()
        
    p1_coords = ca_coords[p1_idx]
    p2_coords = ca_coords[p2_idx]
    
    # Check if lengths are too large, which would cause an ArrayMemoryError in np.sqrt()
    # (e.g., trying to allocate 328 GiB for an 856380 x 34260 array)
    if len(p1_idx) * len(p2_idx) > 50000000:
        # Use chunking to calculate distances instead of one massive broadcast
        interface = set()
        chunk_size = 5000
        for i_start in range(0, len(p1_idx), chunk_size):
            i_end = min(i_start + chunk_size, len(p1_idx))
            p1_chunk = p1_coords[i_start:i_end]
            
            dists = np.sqrt(((p1_chunk[:, None, :] - p2_coords[None, :, :]) ** 2).sum(-1))
            close = dists <= distance_cutoff
            
            for i, row in enumerate(close):
                if row.any():
                    interface.add(ca_keys[p1_idx[i_start + i]])
            for j, col in enumerate(close.T):
                if col.any():
                    interface.add(ca_keys[p2_idx[j]])
        return interface

    dists = np.sqrt(((p1_coords[:, None, :] - p2_coords[None, :, :]) ** 2).sum(-1))
    close = dists <= distance_cutoff
    interface = set()
    for i, row in enumerate(close):
        if row.any():
            interface.add(ca_keys[p1_idx[i]])
    for j, col in enumerate(close.T):
        if col.any():
            interface.add(ca_keys[p2_idx[j]])
    return interface


def filter_atom_array(atom_array, prot1_chains, prot2_chains):
    chains_to_keep = sorted(set(prot1_chains) | set(prot2_chains))
    if not chains_to_keep:
        return None, set()
    chain_mask = np.isin(atom_array.chain_id, chains_to_keep)
    atom_array = atom_array[chain_mask]
    if len(atom_array) == 0:
        return None, set()
    interface_residues = find_interface_residues(atom_array, prot1_chains, prot2_chains)
    return atom_array, interface_residues


def select_assembly(parsed, prot1_chains, prot2_chains, requested_assembly_id=None):
    assemblies = normalize_assemblies(parsed.get("assemblies", {}))
    if not assemblies:
        return None, None, set()

    if requested_assembly_id is not None:
        requested_assembly_id = str(requested_assembly_id)
        if requested_assembly_id not in assemblies:
            return None, None, set()
        assembly_ids = [requested_assembly_id]
    else:
        assembly_ids = list(assemblies.keys())

    best_assembly_id = None
    best_atom_array = None
    best_interface_residues = set()
    best_score = None
    for assembly_id in assembly_ids:
        atom_array = assemblies[assembly_id][0]
        filtered_atom_array, interface_residues = filter_atom_array(
            atom_array, prot1_chains, prot2_chains
        )
        if filtered_atom_array is None or not interface_residues:
            continue
        score = (
            len(interface_residues),
            len(set(map(str, filtered_atom_array.chain_id))),
            len(filtered_atom_array),
        )
        if best_score is None or score > best_score:
            best_assembly_id = assembly_id
            best_atom_array = filtered_atom_array
            best_interface_residues = interface_residues
            best_score = score
    return best_assembly_id, best_atom_array, best_interface_residues


def resolve_cluster(pdb_id, record, cluster_override=None):
    if cluster_override:
        return str(cluster_override)
    for key in ["cluster", "Cluster", "cluster_id", "Cluster ID"]:
        value = record.get(key)
        if value not in (None, "", "nan"):
            return str(value)
    return str(pdb_id)


def resolve_metadata(parsed, pdb_id, record, assembly_id, args):
    metadata = parsed.get("metadata", {})
    deposition_date = args.deposition_date or normalize_scalar(
        metadata.get("deposition_date")
    )
    resolution = (
        args.resolution
        if args.resolution is not None
        else normalize_scalar(metadata.get("resolution"))
    )
    method = args.method or normalize_scalar(metadata.get("method"))
    cluster = resolve_cluster(pdb_id, record, args.cluster)
    return {
        "assembly_id": str(assembly_id),
        "deposition_date": deposition_date,
        "resolution": resolution,
        "method": method,
        "cluster": cluster,
    }


def classify_chain_type(chain_type_value, is_polymer):
    chain_type_name = getattr(chain_type_value, "name", str(chain_type_value))
    if "POLYPEPTIDE" in chain_type_name:
        return "prot"
    if "RIBONUCLEOTIDE" in chain_type_name or "NUCLEIC" in chain_type_name:
        return "nuc"
    if "PEPTIDE" in chain_type_name:
        return "peptide"
    if not is_polymer:
        return "ligand"
    return "other"


def compute_component_counts(atom_array, chain_info):
    counts = {
        "num_polymer_pn_units": 0,
        "n_prot": 0,
        "n_nuc": 0,
        "n_ligand": 0,
        "n_peptide": 0,
    }
    seen_chain_ids = sorted(set(map(str, atom_array.chain_id)))
    for chain_id in seen_chain_ids:
        info = chain_info.get(chain_id, {})
        is_polymer = bool(info.get("is_polymer", False))
        if is_polymer:
            counts["num_polymer_pn_units"] += 1
        chain_class = classify_chain_type(info.get("chain_type"), is_polymer)
        if chain_class == "prot":
            counts["n_prot"] += 1
        elif chain_class == "nuc":
            counts["n_nuc"] += 1
        elif chain_class == "ligand":
            counts["n_ligand"] += 1
        elif chain_class == "peptide":
            counts["n_peptide"] += 1
    return counts


def extract_non_polymer_res_names(atom_array, chain_ids):
    names = set()
    for chain_id in chain_ids:
        mask = (atom_array.chain_id == chain_id) & (atom_array.hetero == True)
        for res_name in atom_array.res_name[mask]:
            names.add(res_name)
    return ",".join(sorted(names))

def build_row_select_hotspots(atom_array, chain1, chain2):
    interface_res = find_interface_residues(atom_array, [chain1], [chain2], distance_cutoff=8.0)
    hotspots = []
    for res in interface_res:
        if res[0] == chain1:
            hotspots.append(
                make_residue_tag(chain1, res[1], res[2] if len(res) > 2 else "")
            )
    hotspots = sorted(hotspots)
    hotspot_json = {
        "chain": chain1,
        "items": [{"tag": tag} for tag in hotspots],
        "n_hotspot_tokens": len(hotspots),
        "source": "geometry_interface_8A",
        "label_semantics": "interface_patch",
    }
    return ",".join(hotspots) if hotspots else "", interface_res, json.dumps(hotspot_json, ensure_ascii=False)

def build_idr_feature_payload(atom_array, chain1, chain2, interface_res, record, bioinf_context=None):
    payload = {}
    chain1_mask = atom_array.chain_id == chain1
    chain1_res_ids = atom_array.res_id[chain1_mask]
    chain1_ins_codes = getattr(atom_array, "ins_code", [""] * len(chain1_res_ids))
    if isinstance(chain1_ins_codes, np.ndarray):
        chain1_ins_codes = chain1_ins_codes[chain1_mask]

    interface_patch_keys = set()
    for res in interface_res:
        if res[0] == chain1:
            interface_patch_keys.add(
                make_residue_tag(chain1, res[1], res[2] if len(res) > 2 else "")
            )

    ca_mask = atom_array.atom_name == "CA"
    ca_atoms = atom_array[ca_mask]
    ca_coords = ca_atoms.coord
    ca_chain = ca_atoms.chain_id
    ca_res_id = ca_atoms.res_id
    ca_ins = getattr(ca_atoms, "ins_code", None)
    chain1_idx = []
    chain2_idx = []
    chain1_tags = []
    for i in range(len(ca_atoms)):
        if ca_chain[i] == chain1:
            chain1_idx.append(i)
            chain1_tags.append(
                make_residue_tag(
                    chain1,
                    int(ca_res_id[i]),
                    ca_ins[i] if ca_ins is not None else "",
                )
            )
        elif ca_chain[i] == chain2:
            chain2_idx.append(i)

    min_interface_dist = {}
    if chain1_idx and chain2_idx:
        c1 = ca_coords[chain1_idx]
        c2 = ca_coords[chain2_idx]
        dmat = np.sqrt(((c1[:, None, :] - c2[None, :, :]) ** 2).sum(-1))
        for tag, dist in zip(chain1_tags, dmat.min(axis=1)):
            min_interface_dist[tag] = float(dist)

    residue_to_uniprot, primary_uniprot_id = build_chain_uniprot_mapping(record, "prot1", chain1)
    sequence_map = (bioinf_context or {}).get("sequence_map", {})
    sequence = sequence_map.get(primary_uniprot_id) if primary_uniprot_id else None
    predictions = get_bioinf_predictions(primary_uniprot_id, sequence, bioinf_context)
    iupred_scores = predictions.get("iupred2a", {})
    espritz_scores = predictions.get("espritz", {})
    anchor_scores = predictions.get("anchor2", {})
    idr_threshold = (bioinf_context or {}).get("idr_threshold", 0.5)
    anchor_threshold = (bioinf_context or {}).get("anchor_threshold", 0.5)
    blend_geometry_anchor = (bioinf_context or {}).get("blend_geometry_anchor", True)

    chain1_unique_keys = []
    residue_to_anchor_score = {}
    residue_to_iupred = {}
    residue_to_espritz = {}
    for res_id, ins_code in zip(chain1_res_ids, chain1_ins_codes):
        key = make_residue_tag(chain1, res_id, ins_code)
        if key in residue_to_anchor_score:
            continue
        chain1_unique_keys.append(key)
        base_key = f"{chain1}{int(res_id)}"
        _, uniprot_pos = residue_to_uniprot.get(base_key, (primary_uniprot_id, None))
        residue_to_anchor_score[key] = (
            float(anchor_scores[uniprot_pos])
            if uniprot_pos is not None and uniprot_pos in anchor_scores
            else 0.0
        )
        residue_to_iupred[key] = (
            float(iupred_scores[uniprot_pos])
            if uniprot_pos is not None and uniprot_pos in iupred_scores
            else None
        )
        residue_to_espritz[key] = (
            float(espritz_scores[uniprot_pos])
            if uniprot_pos is not None and uniprot_pos in espritz_scores
            else None
        )

    # Per-chain z-score normalization for idr scores, then weighted fusion
    def _zscore(vals):
        arr = np.array([v for v in vals.values() if v is not None], dtype=float)
        if arr.size == 0:
            return {}
        mu = float(arr.mean())
        sigma = float(arr.std()) if float(arr.std()) > 1e-6 else 1.0
        normalized = {}
        for k, v in vals.items():
            normalized[k] = None if v is None else (float(v) - mu) / sigma
        return normalized

    iupred_z = _zscore(residue_to_iupred)
    espritz_z = _zscore(residue_to_espritz)
    idr_weight_iupred = float((bioinf_context or {}).get("idr_weight_iupred", 0.7))
    idr_weight_espritz = float((bioinf_context or {}).get("idr_weight_espritz", 0.3))

    # Select top-k local maxima peaks and expand window
    anchor_peak_keys = compute_anchor_peak_keys(
        residue_keys=chain1_unique_keys,
        residue_to_anchor_score=residue_to_anchor_score,
        threshold=anchor_threshold,
    )
    peak_k = int((bioinf_context or {}).get("anchor_peak_top_k", 3))
    if peak_k > 0 and len(anchor_peak_keys) > peak_k:
        # Keep highest k peaks by anchor_score
        sorted_peaks = sorted(anchor_peak_keys, key=lambda k: residue_to_anchor_score.get(k, 0.0), reverse=True)
        anchor_peak_keys = set(sorted_peaks[:peak_k])
    peak_window = int((bioinf_context or {}).get("anchor_peak_window", 2))
    if peak_window > 0:
        # Expand peak to ±peak_window residues
        expanded = set(anchor_peak_keys)
        # Build an index mapping for quick neighborhood expansion
        key_to_index = {k: i for i, k in enumerate(chain1_unique_keys)}
        for k in list(anchor_peak_keys):
            idx = key_to_index.get(k, None)
            if idx is None:
                continue
            for offset in range(-peak_window, peak_window + 1):
                j = idx + offset
                if 0 <= j < len(chain1_unique_keys):
                    expanded.add(chain1_unique_keys[j])
        anchor_peak_keys = expanded

    seen = set()
    for res_id, ins_code in zip(chain1_res_ids, chain1_ins_codes):
        key = make_residue_tag(chain1, res_id, ins_code)
        if key in seen:
            continue
        seen.add(key)
        base_key = f"{chain1}{int(res_id)}"
        uniprot_id, uniprot_pos = residue_to_uniprot.get(base_key, (primary_uniprot_id, None))
        # Weighted fusion of z-scored disorder predictions
        iup = residue_to_iupred.get(key, None)
        esp = residue_to_espritz.get(key, None)
        iup_z = iupred_z.get(key, None)
        esp_z = espritz_z.get(key, None)
        if iup_z is not None or esp_z is not None:
            zi = 0.0 if iup_z is None else float(iup_z)
            ze = 0.0 if esp_z is None else float(esp_z)
            fused = idr_weight_iupred * zi + idr_weight_espritz * ze
            # Map to [0,1] via logistic
            idr_score = float(1.0 / (1.0 + np.exp(-fused)))
        else:
            # If no predictor available, fallback to mild prior instead of 1.0
            idr_score = 0.6
        predicted_anchor = 0
        anchor_score = 0.0
        if uniprot_pos is not None and uniprot_pos in anchor_scores:
            anchor_score = float(anchor_scores[uniprot_pos])
            predicted_anchor = int(anchor_score >= anchor_threshold)
        interface_patch = 1 if key in interface_patch_keys else 0
        geometry_anchor = interface_patch
        anchor_peak = 1 if key in anchor_peak_keys else 0
        if anchor_scores:
            combined_anchor = (
                int(anchor_peak or (geometry_anchor and predicted_anchor))
                if blend_geometry_anchor
                else int(anchor_peak)
            )
        else:
            combined_anchor = geometry_anchor
        distance_to_interface = min_interface_dist.get(key)
        hotspot_high_conf = int(
            interface_patch
            and (
                anchor_peak
                or (
                    distance_to_interface is not None
                    and distance_to_interface <= 6.0
                    and idr_score >= max(idr_threshold, 0.6)
                )
            )
        )
        payload[key] = {
            "is_idr": int(idr_score >= idr_threshold),
            "idr_score": float(idr_score),
            "is_idr_anchor": int(combined_anchor),
            "distance_to_interface": distance_to_interface,
            "interface_patch": int(interface_patch),
            "hotspot_high_conf": int(hotspot_high_conf),
            "anchor_peak": int(anchor_peak),
            "anchor_geometry": int(geometry_anchor),
            "anchor_predicted": int(predicted_anchor),
            "anchor_score": float(anchor_score),
            "uniprot_id": uniprot_id,
            "uniprot_pos": uniprot_pos,
        }
    return json.dumps(payload)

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
    atom_array,
    component_counts,
    bioinf_context=None,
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
        if chain1 not in chain_to_iid or not chain_is_usable(atom_array, chain1):
            continue
        for chain2 in prot2_chains:
            if chain2 not in chain_to_iid or not chain_is_usable(atom_array, chain2):
                continue
            pn_unit_1_iid = chain_to_iid[chain1]
            pn_unit_2_iid = chain_to_iid[chain2]
            example_id = build_example_id(pdb_id, assembly_id, pn_unit_1_iid, pn_unit_2_iid)
            
            # [V8 HOTSPOT INJECTION] 自动计算并注入 select_hotspots 引导信息
            # V9.0 修正：改为只根据当前的 chain1 (IDP) 和 chain2 (Binder) 计算热点，防止多链交叉污染
            select_hotspots_str, interface_res, select_hotspots_json = build_row_select_hotspots(atom_array, chain1, chain2)
            
            # [V9.0 IDP TOKEN INJECTION] 计算并注入 IDR 1D 特征
            idr_features_json = build_idr_feature_payload(
                atom_array,
                chain1,
                chain2,
                interface_res,
                record,
                bioinf_context=bioinf_context,
            )

            rows.append(
                {
                    "example_id": example_id,
                    "pdb_id": pdb_id,
                    "assembly_id": assembly_id,
                    "deposition_date": deposition_date,
                    "resolution": resolution,
                    "num_polymer_pn_units": component_counts["num_polymer_pn_units"],
                    "method": method,
                    "cluster": cluster,
                    "n_prot": component_counts["n_prot"],
                    "n_nuc": component_counts["n_nuc"],
                    "n_ligand": component_counts["n_ligand"],
                    "n_peptide": component_counts["n_peptide"],
                    "pn_unit_1_iid": pn_unit_1_iid,
                    "pn_unit_2_iid": pn_unit_2_iid,
                    # V9.0 修正：正确提取 non_polymer (ligand) 残基名称，而非错写成链 IID
                    "pn_unit_1_non_polymer_res_names": extract_non_polymer_res_names(atom_array, prot1_chains),
                    "pn_unit_2_non_polymer_res_names": extract_non_polymer_res_names(atom_array, prot2_chains),
                    "is_inter_molecule": True,
                    "all_pn_unit_iids_after_processing": json.dumps(all_iids),
                    "involves_loi": True,
                    "select_hotspots": select_hotspots_str, # 注入用于 RF3 训练的强引导信号
                    "select_hotspots_json": select_hotspots_json, # 结构化热点字段，供 prepare/transform 稳定使用
                    "idr_features_json": idr_features_json, # V9.0 新增
                    "n_atoms": int(len(atom_array)),
                    "n_ca": int((atom_array.atom_name == "CA").sum()),
                    "has_nan": bool(np.isnan(atom_array.coord).any()),
                    "has_inf": bool(np.isinf(atom_array.coord).any()),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="./dataset_filter")
    parser.add_argument("--output_dir", default="./dataset")
    parser.add_argument("--assembly_id", default=None)
    parser.add_argument("--deposition_date", default=None)
    parser.add_argument("--resolution", type=float, default=None)
    parser.add_argument("--method", default=None)
    parser.add_argument("--cluster", default=None)
    parser.add_argument("--batch_idx", type=int, default=0, help="Batch index for parallel processing")
    parser.add_argument("--total_batches", type=int, default=1, help="Total number of batches")
    parser.add_argument("--uniprot_seq_json", default=None, help="Optional path to Uniprot_seq.json")
    parser.add_argument("--disobind_uniprot_seq_json", default=None, help="Optional path to Disobind_Uniprot_seq.json")
    parser.add_argument("--bioinf_cache_dir", default=None, help="Cache directory for external bioinformatics predictor outputs")
    parser.add_argument("--iupred2a_cmd", default=None, help="Command template for IUPred2A; may include {input_fasta}")
    parser.add_argument("--espritz_cmd", default=None, help="Command template for ESpritz; may include {input_fasta}")
    parser.add_argument("--anchor2_cmd", default=None, help="Command template for ANCHOR2; may include {input_fasta}")
    parser.add_argument("--idr_threshold", type=float, default=0.5)
    parser.add_argument("--anchor_threshold", type=float, default=0.5)
    parser.add_argument("--disable_geometry_anchor_blend", action="store_true")
    args = parser.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)
    idr_dir = os.path.join(input_dir, "IDR_PDBs")
    out_idr_dir = os.path.join(output_dir, "IDR_PDBs")
    out_cif_dir = os.path.join(output_dir, "Combined_PDBs")

    if args.batch_idx == 0:
        copy_dataset(input_dir, output_dir)
    os.makedirs(out_idr_dir, exist_ok=True)
    os.makedirs(out_cif_dir, exist_ok=True)

    all_files = sorted(glob.glob(os.path.join(idr_dir, "*.json")))
    if args.total_batches > 1:
        my_files = all_files[args.batch_idx :: args.total_batches]
    else:
        my_files = all_files

    bioinf_context = {
        "sequence_map": load_uniprot_sequence_map(
            input_dir,
            output_dir,
            explicit_seq_json=args.uniprot_seq_json,
            explicit_disobind_json=args.disobind_uniprot_seq_json,
        ),
        "commands": {
            "iupred2a": args.iupred2a_cmd,
            "espritz": args.espritz_cmd,
            "anchor2": args.anchor2_cmd,
        },
        "cache_dir": args.bioinf_cache_dir,
        "idr_threshold": args.idr_threshold,
        "anchor_threshold": args.anchor_threshold,
        "blend_geometry_anchor": not args.disable_geometry_anchor_blend,
    }

    rows = []
    for path in my_files:
        pdb_id, record = load_idr_record(path)
        prot1_chains = sorted(set(record.get("prot1", {}).get("Asym ID", [])))
        prot2_chains = sorted(set(record.get("prot2", {}).get("Asym ID", [])))
        dest_cif = os.path.join(out_cif_dir, f"{pdb_id}.cif")
        
        if not os.path.exists(dest_cif):
            temp_cif = f"{dest_cif}.{os.getpid()}"
            downloaded = download_mmcif(pdb_id, temp_cif)
            if downloaded:
                os.rename(temp_cif, dest_cif)
            else:
                if os.path.exists(temp_cif):
                    os.remove(temp_cif)
                fallback = os.path.join(input_dir, "Combined_PDBs", f"{pdb_id}.cif")
                if os.path.exists(fallback):
                    shutil.copy2(fallback, temp_cif)
                    os.rename(temp_cif, dest_cif)
                else:
                    continue
        try:
            parsed = load_parsed_structure(dest_cif)
        except Exception:
            continue

        assembly_id, atom_array, interface_residues = select_assembly(
            parsed,
            prot1_chains,
            prot2_chains,
            requested_assembly_id=args.assembly_id,
        )
        if atom_array is None or not interface_residues:
            if atom_array is not None:
                del atom_array
            continue

        metadata = resolve_metadata(parsed, pdb_id, record, assembly_id, args)
        chain_info = normalize_chain_info(parsed.get("chain_info", {}))
        chain_to_iid, all_iids = build_chain_iid_map(atom_array)
        component_counts = compute_component_counts(atom_array, chain_info)
        rows.extend(
            build_rows(
                pdb_id,
                record,
                chain_to_iid,
                all_iids,
                metadata["assembly_id"],
                metadata["deposition_date"],
                metadata["resolution"],
                metadata["method"],
                metadata["cluster"],
                atom_array,
                component_counts,
                bioinf_context=bioinf_context,
            )
        )
        del atom_array
        import gc
        gc.collect()

    os.makedirs(output_dir, exist_ok=True)
    if args.total_batches > 1:
        output_parquet = os.path.join(output_dir, f"interfaces_df_train_part_{args.batch_idx}.parquet")
    else:
        output_parquet = os.path.join(output_dir, "interfaces_df_train.parquet")
        
    df = pd.DataFrame(rows)
    df.to_parquet(output_parquet, index=False)
    print(output_parquet)


if __name__ == "__main__":
    main()
