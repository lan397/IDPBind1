# from atomworks.ml.utils.token import get_token_masks, get_token_starts
import hashlib
import json
import os
import pickle
import re
import atexit
from typing import Any

import biotite.structure as struc
import numpy as np
from assertpy import assert_that
from atomworks.ml.preprocessing.utils.structure_utils import (
    get_atom_mask_from_cell_list,
)
from atomworks.ml.transforms._checks import (
    check_atom_array_annotation,
    check_contains_keys,
    check_is_instance,
)
from atomworks.ml.transforms.atom_array import atom_id_to_atom_idx, atom_id_to_token_idx
from atomworks.ml.transforms.base import Transform
from atomworks.ml.transforms.crop import (
    get_spatial_crop_center,
    get_token_count,
    resize_crop_info_if_too_many_atoms,
)
from atomworks.ml.utils.token import (
    get_af3_token_center_coords,
    get_af3_token_center_masks,
    get_token_starts,
    spread_token_wise,
)
from biotite.structure import AtomArray
from rfd3.transforms.conditioning_utils import sample_island_tokens
from scipy.spatial import KDTree

from foundry.utils.ddp import RankedLogger

ranked_logger = RankedLogger(__name__, rank_zero_only=True)
_PARSED_METADATA_MEMO: dict[tuple[str, str], Any] = {}
_METADATA_CACHE_STATS: dict[str, dict[str, int]] = {}


def _flush_metadata_cache_stats():
    cache_root = _get_metadata_cache_root()
    if not cache_root or not _METADATA_CACHE_STATS:
        return
    stats_dir = os.path.join(cache_root, "_stats")
    os.makedirs(stats_dir, exist_ok=True)
    stats_path = os.path.join(stats_dir, f"metadata_pid{os.getpid()}.json")
    tmp_path = f"{stats_path}.tmp"
    payload = {
        "pid": os.getpid(),
        "namespaces": _METADATA_CACHE_STATS,
    }
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, sort_keys=True)
        os.replace(tmp_path, stats_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


atexit.register(_flush_metadata_cache_stats)

# NOTE: This transform is based off of `rf_diffusion_aa.rf_diffusion.ppi.FindHotspotsTrainingTransform`
# However, this is progressing piecewise, and many features of that transform are not yet implemented.
# If this seems to be working, those should definitely be added in the future!

# NOTE: In contrast to RFD, we are providing hotspots at the atom level, not the residue level.
# Future hotspot subsampling schemes might want to avoid giving redundant information via (say) bonded atoms


def get_hotspot_atoms(atom_array, binder_pn_unit_iid, distance_cutoff=4.5):
    """Get hotspot atoms for a given distance cutoff.

    Args:
        atom_array (AtomArray): The atom array containing the protein structure.
        binder_pn_unit_iid (str): The chain ID of the binder (diffused chain).
        distance_cutoff (float): The interchain distance cutoff that defines hotspot atoms.

    Hotspots are atoms on non-binder chains that are within the distance cutoff of some residue on the binder.
    Residue distances are computed as the minimum pairwise distance between the two atoms.
    """

    # We can only perform distance computations on atoms with non-NaN coordinates
    nan_coords_mask = np.any(np.isnan(atom_array.coord), axis=1)
    non_nan_atom_array = atom_array[~nan_coords_mask]

    binder_atom_array = non_nan_atom_array[
        non_nan_atom_array.pn_unit_iid == binder_pn_unit_iid
    ]

    # Perform the hotspot computation
    cell_list = struc.CellList(non_nan_atom_array, cell_size=distance_cutoff)

    full_contacting_atom_mask = get_atom_mask_from_cell_list(
        binder_atom_array.coord, cell_list, len(non_nan_atom_array), distance_cutoff
    )  # (n_query, n_cell_list)
    contacting_atoms_mask = np.any(full_contacting_atom_mask, axis=0)  # (n_cell_list,)

    # Filter out atoms in the binder chain
    non_query_atoms_mask = non_nan_atom_array.pn_unit_iid != binder_pn_unit_iid
    hotspot_atom_mask = contacting_atoms_mask & non_query_atoms_mask

    # Convert from mask over non-nan coords to mask over all coords
    full_hotspot_atom_mask = np.zeros(len(atom_array), dtype=bool)
    full_hotspot_atom_mask[~nan_coords_mask] = hotspot_atom_mask

    return full_hotspot_atom_mask


def get_data_value(data: dict[str, Any], key: str):
    if key in data:
        return data[key]
    extra_info = data.get("extra_info")
    if extra_info is not None:
        return extra_info.get(key)
    return None


def _is_missing_metadata(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value == "")


def _get_metadata_cache_root() -> str:
    return os.getenv("FOUNDRY_PPI_METADATA_CACHE_DIR", "").strip()


def _record_metadata_cache_stat(cache_namespace: str, stat_name: str):
    namespace_stats = _METADATA_CACHE_STATS.setdefault(
        cache_namespace, {"hits": 0, "misses": 0, "writes": 0}
    )
    namespace_stats[stat_name] = namespace_stats.get(stat_name, 0) + 1


def _load_json_metadata_cached(raw_json: Any, cache_namespace: str) -> Any:
    if _is_missing_metadata(raw_json):
        return None
    if isinstance(raw_json, dict):
        return raw_json
    if not isinstance(raw_json, str):
        return None

    cache_key = (cache_namespace, hashlib.sha1(raw_json.encode("utf-8")).hexdigest())
    if cache_key in _PARSED_METADATA_MEMO:
        _record_metadata_cache_stat(cache_namespace, "hits")
        return _PARSED_METADATA_MEMO[cache_key]

    cache_root = _get_metadata_cache_root()
    cache_path = None
    if cache_root:
        cache_dir = os.path.join(cache_root, cache_namespace)
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"{cache_key[1]}.pkl")
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    payload = pickle.load(f)
                _PARSED_METADATA_MEMO[cache_key] = payload
                _record_metadata_cache_stat(cache_namespace, "hits")
                return payload
            except Exception:
                pass

    try:
        payload = json.loads(raw_json)
    except Exception:
        return None

    _record_metadata_cache_stat(cache_namespace, "misses")
    _PARSED_METADATA_MEMO[cache_key] = payload
    if cache_path is not None:
        tmp_path = f"{cache_path}.tmp.{os.getpid()}"
        try:
            with open(tmp_path, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, cache_path)
            _record_metadata_cache_stat(cache_namespace, "writes")
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
    return payload


def _extract_hotspot_tags_from_idr_features(
    idr_features_json: Any,
    feature_priority: tuple[str, ...] = ("hotspot_high_conf", "interface_patch"),
) -> list[str]:
    if _is_missing_metadata(idr_features_json):
        return []
    payload = _load_json_metadata_cached(idr_features_json, "idr_features")

    if not isinstance(payload, dict):
        return []

    for feature_key in feature_priority:
        tags = [
            str(tag).strip()
            for tag, features in payload.items()
            if isinstance(features, dict) and bool(features.get(feature_key, 0))
        ]
        tags = [tag for tag in tags if tag]
        if tags:
            return tags
    return []


def _count_positive_idr_feature_tags(
    idr_features_json: Any,
    feature_priority: tuple[str, ...] = ("hotspot_high_conf", "interface_patch"),
) -> int:
    if _is_missing_metadata(idr_features_json):
        return 0
    payload = _load_json_metadata_cached(idr_features_json, "idr_features")
    if not isinstance(payload, dict):
        return 0
    for feature_key in feature_priority:
        count = sum(
            1
            for features in payload.values()
            if isinstance(features, dict) and bool(features.get(feature_key, 0))
        )
        if count > 0:
            return count
    return 0


def _count_select_hotspot_items(select_hotspots_json: Any, select_hotspots: Any) -> int:
    if not _is_missing_metadata(select_hotspots_json):
        try:
            payload = _load_json_metadata_cached(
                select_hotspots_json, "select_hotspots"
            )
            items = payload.get("items", []) if isinstance(payload, dict) else []
            tags = [
                str(item.get("tag", "")).strip()
                for item in items
                if isinstance(item, dict)
            ]
            return len([tag for tag in tags if tag])
        except Exception:
            pass
    if not _is_missing_metadata(select_hotspots):
        entries = [entry.strip() for entry in str(select_hotspots).split(",") if entry.strip()]
        return len(entries)
    return 0


def normalize_select_hotspots(
    select_hotspots: Any,
    select_hotspots_json: Any = None,
    idr_features_json: Any = None,
) -> str:
    if not _is_missing_metadata(select_hotspots_json):
        try:
            payload = _load_json_metadata_cached(
                select_hotspots_json, "select_hotspots"
            )
            items = payload.get("items", []) if isinstance(payload, dict) else []
            tags = [str(item.get("tag", "")).strip() for item in items if isinstance(item, dict)]
            tags = [tag for tag in tags if tag]
            if tags:
                return ",".join(tags)
        except Exception:
            pass
    if not _is_missing_metadata(select_hotspots):
        return str(select_hotspots)
    tags = _extract_hotspot_tags_from_idr_features(idr_features_json)
    if tags:
        return ",".join(tags)
    return ""


def _normalize_tag_value(tag: str) -> str:
    return str(tag).strip()


def _normalize_chain_like_value(value: Any) -> str:
    value = str(value).strip()
    if value in {"", "?", ".", "None", "nan"}:
        return ""
    return value


def _get_annotation_value(atom_array: AtomArray, annotation_name: str, index: int) -> str:
    if annotation_name not in atom_array.get_annotation_categories():
        return ""
    return _normalize_chain_like_value(atom_array.get_annotation(annotation_name)[index])


def _expand_chain_id_aliases(chain_like: Any) -> set[str]:
    raw_value = _normalize_chain_like_value(chain_like)
    if not raw_value:
        return set()

    aliases = {raw_value}

    # `pn_unit_iid` and parsed chain identifiers may appear as `A_1` or `A-1`;
    # hotspot metadata is usually written against the original author chain `A`.
    aliases.add(raw_value.replace("_", "-"))
    aliases.add(raw_value.replace("-", "_"))

    if "_" in raw_value:
        aliases.add(raw_value.split("_")[0])
    if "-" in raw_value:
        aliases.add(raw_value.split("-")[0])

    suffix_match = re.match(r"^(.+?)[_-]\d+$", raw_value)
    if suffix_match:
        aliases.add(suffix_match.group(1))

    return {alias for alias in aliases if alias}


def _get_insertion_code(atom_array: AtomArray, index: int) -> str:
    if "ins_code" not in atom_array.get_annotation_categories():
        return ""
    ins_code = _normalize_chain_like_value(atom_array.ins_code[index])
    return ins_code


def _get_residue_chain_aliases(
    atom_array: AtomArray,
    index: int,
    *,
    include_pn_unit_iid: bool = True,
) -> set[str]:
    chain_like_values = {
        _get_annotation_value(atom_array, "chain_id", index),
        _get_annotation_value(atom_array, "auth_asym_id", index),
        _get_annotation_value(atom_array, "label_asym_id", index),
    }
    if include_pn_unit_iid:
        chain_like_values.add(_get_annotation_value(atom_array, "pn_unit_iid", index))

    aliases = set()
    for chain_like in chain_like_values:
        aliases |= _expand_chain_id_aliases(chain_like)
    return {alias for alias in aliases if alias}


def _build_residue_tag_variants(
    atom_array: AtomArray,
    index: int,
    *,
    include_pn_unit_iid: bool = True,
) -> set[str]:
    res_id = int(atom_array.res_id[index])
    ins_code = _get_insertion_code(atom_array, index)

    tag_variants = set()
    for alias in _get_residue_chain_aliases(
        atom_array,
        index,
        include_pn_unit_iid=include_pn_unit_iid,
    ):
        tag_variants.add(f"{alias}{res_id}{ins_code}")
        tag_variants.add(f"{alias}{res_id}")

    return {variant for variant in tag_variants if variant}


def _build_chain_ordinal_tag_variants_by_residue_start(
    atom_array: AtomArray,
    residue_starts: np.ndarray,
    *,
    include_pn_unit_iid: bool = True,
) -> dict[int, set[str]]:
    """Build fallback tags using chain-local residue ordinals (A1, A2, ...).

    Some repaired CIFs preserve author residue numbering (e.g. 565-587), while
    hotspot metadata uses chain-local sequential numbering (e.g. B1-B23). We
    only use these ordinal tags as a second-pass fallback when exact residue-id
    matching yields no hits for the sample.
    """
    alias_to_ordinal: dict[str, int] = {}
    residue_start_to_variants: dict[int, set[str]] = {}

    for start in residue_starts:
        ins_code = _get_insertion_code(atom_array, int(start))
        aliases = _get_residue_chain_aliases(
            atom_array,
            int(start),
            include_pn_unit_iid=include_pn_unit_iid,
        )
        stable_ordinal = None
        for annotation_name in ("within_poly_res_idx", "within_chain_instance_res_idx"):
            if annotation_name not in atom_array.get_annotation_categories():
                continue
            raw_value = atom_array.get_annotation(annotation_name)[int(start)]
            try:
                if np.isfinite(raw_value):
                    candidate = int(raw_value)
                    if candidate > 0:
                        stable_ordinal = candidate
                        break
            except (TypeError, ValueError):
                continue
        variants = set()
        for alias in sorted(aliases):
            if stable_ordinal is not None:
                ordinal = stable_ordinal
            else:
                alias_to_ordinal[alias] = alias_to_ordinal.get(alias, 0) + 1
                ordinal = alias_to_ordinal[alias]
            variants.add(f"{alias}{ordinal}{ins_code}")
            variants.add(f"{alias}{ordinal}")
        residue_start_to_variants[int(start)] = variants

    return residue_start_to_variants


def _strip_insertion_code(tag: str) -> str:
    tag = _normalize_tag_value(tag)
    return re.sub(r"([A-Za-z]+)(-?\d+)[A-Za-z]$", r"\1\2", tag)


def get_atom_mask_from_select_hotspots(
    atom_array: AtomArray,
    select_hotspots: str,
    binder_pn_unit_iid: str | None = None,
):
    hotspot_entries = [entry.strip() for entry in str(select_hotspots).split(",") if entry.strip()]
    if not hotspot_entries:
        return np.zeros(len(atom_array), dtype=bool)
    hotspot_entry_variants = set()
    for entry in hotspot_entries:
        hotspot_entry_variants.add(_normalize_tag_value(entry))
        hotspot_entry_variants.add(_strip_insertion_code(entry))

    residue_starts = get_token_starts(atom_array)
    residue_ends = np.concatenate([residue_starts[1:], [len(atom_array)]])
    hotspot_residue_mask = np.array(
        [
            bool(
                _build_residue_tag_variants(atom_array, start) & hotspot_entry_variants
            )
            for start in residue_starts
        ],
        dtype=bool,
    )
    if not np.any(hotspot_residue_mask):
        ordinal_variants_by_start = _build_chain_ordinal_tag_variants_by_residue_start(
            atom_array, residue_starts
        )
        hotspot_residue_mask = np.array(
            [
                bool(ordinal_variants_by_start[int(start)] & hotspot_entry_variants)
                for start in residue_starts
            ],
            dtype=bool,
        )
    if not np.any(hotspot_residue_mask):
        return np.zeros(len(atom_array), dtype=bool)

    hotspot_atom_mask = np.zeros(len(atom_array), dtype=bool)
    for is_hotspot_residue, start, end in zip(
        hotspot_residue_mask, residue_starts, residue_ends, strict=True
    ):
        if is_hotspot_residue:
            hotspot_atom_mask[start:end] = True

    if binder_pn_unit_iid is not None:
        hotspot_atom_mask &= atom_array.pn_unit_iid != binder_pn_unit_iid

    return hotspot_atom_mask


def get_preferred_crop_center_mask(
    atom_array: AtomArray,
    can_be_crop_center: np.ndarray,
    binder_pn_unit_iid: str,
    select_hotspots: str | None = None,
    idr_features_json: str | dict[str, Any] | None = None,
    prefer_idr_anchor_when_no_hotspot: bool = True,
) -> np.ndarray:
    hotspot_atom_mask, _, _, _ = build_hotspot_atom_mask(
        atom_array=atom_array,
        binder_pn_unit_iid=binder_pn_unit_iid,
        select_hotspots=select_hotspots,
        idr_features_json=idr_features_json,
        hotspot_max_distance=None,
    )
    invalid_coord_mask = ~np.isfinite(atom_array.coord).all(axis=1)

    hotspot_crop_center_mask = (can_be_crop_center | invalid_coord_mask) & hotspot_atom_mask
    if np.any(hotspot_crop_center_mask):
        return hotspot_crop_center_mask

    if prefer_idr_anchor_when_no_hotspot and not _is_missing_metadata(idr_features_json):
        anchor_atom_mask = get_atom_mask_from_idr_features(
            atom_array=atom_array,
            raw_json=idr_features_json,
            feature_key="is_idr_anchor",
            binder_pn_unit_iid=binder_pn_unit_iid,
        )
        anchor_crop_center_mask = (can_be_crop_center | invalid_coord_mask) & anchor_atom_mask
        if np.any(anchor_crop_center_mask):
            return anchor_crop_center_mask

    if np.any(can_be_crop_center):
        return can_be_crop_center

    if np.any(hotspot_atom_mask):
        return hotspot_atom_mask

    if prefer_idr_anchor_when_no_hotspot and not _is_missing_metadata(idr_features_json):
        anchor_atom_mask = get_atom_mask_from_idr_features(
            atom_array=atom_array,
            raw_json=idr_features_json,
            feature_key="is_idr_anchor",
            binder_pn_unit_iid=binder_pn_unit_iid,
        )
        if np.any(anchor_atom_mask):
            return anchor_atom_mask

    non_binder_atom_mask = atom_array.pn_unit_iid != binder_pn_unit_iid
    if np.any(non_binder_atom_mask):
        return non_binder_atom_mask

    return np.ones(len(atom_array), dtype=bool)


def _safe_token_center_mask(atom_array: AtomArray) -> np.ndarray:
    n_tokens = get_token_count(atom_array)
    try:
        token_center_mask = get_af3_token_center_masks(atom_array)
        if int(np.sum(token_center_mask)) == n_tokens:
            return token_center_mask
    except Exception:
        pass

    token_center_mask = np.zeros(len(atom_array), dtype=bool)
    token_center_mask[get_token_starts(atom_array)] = True
    return token_center_mask


def _safe_token_center_coords(
    atom_array: AtomArray,
    token_center_mask: np.ndarray,
) -> np.ndarray:
    try:
        token_coords = get_af3_token_center_coords(atom_array)
        if len(token_coords) == int(np.sum(token_center_mask)):
            return token_coords
    except Exception:
        pass
    return atom_array.coord[token_center_mask]


def build_hotspot_atom_mask(
    atom_array: AtomArray,
    binder_pn_unit_iid: str,
    select_hotspots: str | None,
    idr_features_json: str | dict[str, Any] | None,
    hotspot_max_distance: float | None = None,
) -> tuple[np.ndarray, float, float, float]:
    hotspot_atom_mask = np.zeros(len(atom_array), dtype=bool)
    source_select = 0.0
    source_idr = 0.0
    source_geometry = 0.0

    if not _is_missing_metadata(select_hotspots):
        hotspot_atom_mask = get_atom_mask_from_select_hotspots(
            atom_array,
            select_hotspots=select_hotspots,
            binder_pn_unit_iid=binder_pn_unit_iid,
        )
        if np.any(hotspot_atom_mask):
            source_select = 1.0

    if not np.any(hotspot_atom_mask):
        hotspot_atom_mask = get_atom_mask_from_idr_features(
            atom_array=atom_array,
            raw_json=idr_features_json,
            feature_key="hotspot_high_conf",
            binder_pn_unit_iid=binder_pn_unit_iid,
        )
        if np.any(hotspot_atom_mask):
            source_idr = 1.0

    if not np.any(hotspot_atom_mask):
        hotspot_atom_mask = get_atom_mask_from_idr_features(
            atom_array=atom_array,
            raw_json=idr_features_json,
            feature_key="interface_patch",
            binder_pn_unit_iid=binder_pn_unit_iid,
        )
        if np.any(hotspot_atom_mask):
            source_idr = 1.0

    if (
        not np.any(hotspot_atom_mask)
        and hotspot_max_distance is not None
    ):
        hotspot_atom_mask = get_hotspot_atoms(
            atom_array,
            binder_pn_unit_iid=binder_pn_unit_iid,
            distance_cutoff=hotspot_max_distance,
        )
        if np.any(hotspot_atom_mask):
            source_geometry = 1.0

    return hotspot_atom_mask, source_select, source_idr, source_geometry


def get_atom_mask_from_idr_features(
    atom_array: AtomArray,
    raw_json: str | dict[str, Any] | None,
    feature_key: str,
    binder_pn_unit_iid: str | None = None,
) -> np.ndarray:
    if _is_missing_metadata(raw_json):
        return np.zeros(len(atom_array), dtype=bool)

    features_map = _load_json_metadata_cached(raw_json, "idr_features")

    if not isinstance(features_map, dict):
        return np.zeros(len(atom_array), dtype=bool)

    atom_mask = np.zeros(len(atom_array), dtype=bool)
    for i in range(len(atom_array)):
        tag_variants = _build_residue_tag_variants(atom_array, i)
        for tag in tag_variants:
            feature_dict = features_map.get(tag)
            if feature_dict and feature_dict.get(feature_key):
                atom_mask[i] = True
                break

    if not np.any(atom_mask):
        residue_starts = struc.get_residue_starts(atom_array)
        ordinal_variants_by_start = _build_chain_ordinal_tag_variants_by_residue_start(
            atom_array, residue_starts
        )
        residue_ends = np.concatenate([residue_starts[1:], [len(atom_array)]])
        for start, end in zip(residue_starts, residue_ends, strict=True):
            for tag in ordinal_variants_by_start[int(start)]:
                feature_dict = features_map.get(tag)
                if feature_dict and feature_dict.get(feature_key):
                    atom_mask[start:end] = True
                    break

    if binder_pn_unit_iid is not None:
        atom_mask &= atom_array.pn_unit_iid != binder_pn_unit_iid

    return atom_mask


def get_secondary_structure_types(atom_array: AtomArray) -> np.ndarray:
    """Get the secondary structure types for a given atom array.

    For now, only three categories will be one-hot encoded: helix, sheet, and loop.
    """
    ss_types = np.zeros((atom_array.array_length(), 3), dtype=bool)

    # HACK: Temporarily overwrite res_id with token_id so that the sse_array will have length n_tokens
    actual_res_id = atom_array.res_id.copy()
    atom_array.res_id = atom_array.token_id

    # Since annotate_sse detects chainbreaks based on res_id discontinuities, we create discontinuities where needed
    _, chain_offsets = np.unique(atom_array.chain_iid, return_inverse=True)
    atom_array.res_id += chain_offsets

    # Compute secondary structure information
    sse_array = struc.annotate_sse(atom_array)
    assert len(sse_array) == len(
        np.unique(atom_array.token_id)
    ), "SSE array length does not match number of tokens."

    # Restore original res_id
    atom_array.res_id = actual_res_id

    sse_array = spread_token_wise(atom_array, sse_array)
    ss_types[:, 0] = sse_array == "a"
    ss_types[:, 1] = sse_array == "b"
    ss_types[:, 2] = sse_array == "c"

    return ss_types


class AddGlobalIsNonLoopyFeature(Transform):
    """Add feature indicating whether the global loop content in the non-motif region is below 30%.

    For this initial implementation, only three categories will be one-hot encoded: helix, sheet, and loop.
    """

    def check_input(self, data: dict[str, Any]) -> None:
        check_contains_keys(data, ["atom_array"])
        check_is_instance(data, "atom_array", AtomArray)
        check_atom_array_annotation(data, ["is_motif_token"])

    def forward(self, data: dict[str, Any]) -> dict[str, Any]:
        atom_array = data["atom_array"]

        # Compute all ground-truth secondary structure types for the binder chain.
        # For now boolean, later could include distances as in RFD. But maybe that's better as a 2D condition
        gt_secondary_structures = get_secondary_structure_types(atom_array)
        atom_array.set_annotation("is_loop_gt", gt_secondary_structures[:, 2])

        is_motif_atom = atom_array.is_motif_token
        is_non_loopy = atom_array.is_loop_gt[~is_motif_atom].mean() < 0.3
        is_non_loopy_annot = np.full(
            atom_array.array_length(), 1 if is_non_loopy else -1, dtype=int
        )

        atom_array.set_annotation("is_non_loopy", is_non_loopy_annot)

        # HACK: Enables adding as atom-level features as well
        atom_array.set_annotation("is_non_loopy_atom_level", is_non_loopy_annot)

        return data


class Add1DSSFeature(Transform):
    """Add secondary structure features to training examples.

    For this initial implementation, only three categories will be one-hot encoded: helix, sheet, and loop.
    """

    def __init__(
        self,
        max_secondary_structure_frac_to_provide: float = 0.4,
        min_ss_island_len: int = 1,
        max_ss_island_len: int = 10,  # Might want to expand later, this is only average. Done for now to avoid over-conditioning.
        n_islands_max: int = 3,
    ):
        self.max_secondary_structure_frac_to_provide = (
            max_secondary_structure_frac_to_provide
        )
        self.min_ss_island_len = min_ss_island_len
        self.max_ss_island_len = max_ss_island_len
        self.n_islands_max = n_islands_max

    def check_input(self, data: dict[str, Any]) -> None:
        check_contains_keys(data, ["atom_array"])
        check_is_instance(data, "atom_array", AtomArray)
        check_atom_array_annotation(data, ["is_motif_token"])

    def forward(self, data: dict[str, Any]) -> dict[str, Any]:
        atom_array = data["atom_array"]

        # Compute all ground-truth secondary structure types for the binder chain.
        gt_secondary_structures = get_secondary_structure_types(atom_array)
        atom_array.set_annotation("is_helix_gt", gt_secondary_structures[:, 0])
        atom_array.set_annotation("is_sheet_gt", gt_secondary_structures[:, 1])
        atom_array.set_annotation("is_loop_gt", gt_secondary_structures[:, 2])

        if not data["conditions"]["add_1d_ss_features"]:
            return data

        # Always add the secondary structure type annotation, even if all zeros
        atom_array.set_annotation(
            "is_helix_conditioning", np.zeros(atom_array.array_length(), dtype=bool)
        )
        atom_array.set_annotation(
            "is_sheet_conditioning", np.zeros(atom_array.array_length(), dtype=bool)
        )
        atom_array.set_annotation(
            "is_loop_conditioning", np.zeros(atom_array.array_length(), dtype=bool)
        )

        # # Uniformly sample a number of tokens to receive secondary structure conditioning, up to the given maximum fraction
        max_residues_with_ss_conditioning = int(
            np.ceil(
                gt_secondary_structures.sum()
                * self.max_secondary_structure_frac_to_provide
            )
        )

        # Compute islands within the subset that is diffused and has secondary structure types.
        token_level_array = atom_array[get_token_starts(atom_array)]
        is_motif_token = token_level_array.is_motif_token
        eligible_for_ss_info_mask = (
            ~is_motif_token
            & token_level_array.is_protein
            & (  # Protein atoms with NaN coordinates would have no secondary structure annotation
                token_level_array.is_helix_gt
                | token_level_array.is_sheet_gt
                | token_level_array.is_loop_gt
            )
        )
        where_to_show_ss = sample_island_tokens(
            eligible_for_ss_info_mask.sum(),
            island_len_min=self.min_ss_island_len,
            island_len_max=self.max_ss_island_len,
            n_islands_min=1,
            n_islands_max=self.n_islands_max,
            max_length=max_residues_with_ss_conditioning,
        )

        # Convert this to a mask over the entire token-level atom array
        token_level_ss_mask = np.zeros(token_level_array.array_length(), dtype=bool)
        token_level_ss_mask[eligible_for_ss_info_mask] = where_to_show_ss
        ss_mask = spread_token_wise(atom_array, token_level_ss_mask)

        # Add the secondary structure type annotation
        atom_array.is_helix_conditioning[ss_mask] = atom_array.is_helix_gt[ss_mask]
        atom_array.is_sheet_conditioning[ss_mask] = atom_array.is_sheet_gt[ss_mask]
        atom_array.is_loop_conditioning[ss_mask] = atom_array.is_loop_gt[ss_mask]

        return data


class AddPPIHotspotFeature(Transform):
    """Add hotspot features to PPI training examples."""

    def __init__(
        self,
        max_hotspots_frac_to_provide: float = 0.2,
        hotspot_max_distance: float = 7.0,
        deterministic_validation: bool = False,
    ):
        """
        Args:
            max_hotspots_frac_to_provide (int): Maximum fraction of ground-truth hotspots to add to the training example.
                The actual number added will be sampled uniformly from 0 to the number dictated by this parameter.
            hotspot_min_distance (float): Maximum distance to the binder for an atom to be considered a hotspot.
        """
        self.max_hotspots_frac_to_provide = max_hotspots_frac_to_provide
        self.hotspot_max_distance = hotspot_max_distance
        self.deterministic_validation = deterministic_validation

    def check_input(self, data: dict[str, Any]) -> None:
        check_contains_keys(data, ["atom_array"])
        check_is_instance(data, "atom_array", AtomArray)
        check_atom_array_annotation(data, ["is_motif_token"])

    def forward(self, data: dict[str, Any]) -> dict[str, Any]:
        atom_array = data["atom_array"]
        is_validation = bool(data.get("is_validation", False))

        atom_array.set_annotation(
            "is_atom_level_hotspot", np.zeros(atom_array.array_length(), dtype=bool)
        )

        # Prefer using crop_info-derived hotspots when available to avoid remapping failures post-crop
        crop_info = data.get("crop_info") or {}
        hotspot_idxs_from_crop = np.array(crop_info.get("hotspot_atom_idxs_in_crop", []), dtype=int)
        if hotspot_idxs_from_crop.size > 0:
            atom_array.set_annotation("is_hotspot_gt", np.zeros(atom_array.array_length(), dtype=bool))
            atom_array.is_hotspot_gt[hotspot_idxs_from_crop] = True
            if is_validation and self.deterministic_validation:
                atom_array.is_atom_level_hotspot[hotspot_idxs_from_crop] = True
                data["hotspot_debug"] = {
                    "raw_select_hotspot_count": float(hotspot_idxs_from_crop.size),
                    "raw_idr_hotspot_count": 0.0,
                    "failed_select_hotspots_parse": 0.0,
                    "failed_idr_hotspot_parse": 0.0,
                    "fallback_geometry_used": 0.0,
                    "hotspot_source_select": 1.0,
                    "hotspot_source_idr": 0.0,
                    "hotspot_source_geometry": 0.0,
                    "hotspot_gt_atom_count": float(hotspot_idxs_from_crop.size),
                    "provided_hotspot_atom_count": float(hotspot_idxs_from_crop.size),
                }
                return data
            max_hotspots_to_keep = int(
                np.ceil(hotspot_idxs_from_crop.size * self.max_hotspots_frac_to_provide)
            )
            num_hotspots_to_keep = max(1, np.random.randint(0, max_hotspots_to_keep + 1))
            hotspots_to_provide = np.random.choice(
                hotspot_idxs_from_crop, size=num_hotspots_to_keep, replace=False
            )
            atom_array.is_atom_level_hotspot[hotspots_to_provide] = True
            data["hotspot_debug"] = {
                "raw_select_hotspot_count": float(hotspot_idxs_from_crop.size),
                "raw_idr_hotspot_count": 0.0,
                "failed_select_hotspots_parse": 0.0,
                "failed_idr_hotspot_parse": 0.0,
                "fallback_geometry_used": 0.0,
                "hotspot_source_select": 1.0,
                "hotspot_source_idr": 0.0,
                "hotspot_source_geometry": 0.0,
                "hotspot_gt_atom_count": float(hotspot_idxs_from_crop.size),
            }
            return data

        raw_select_hotspots = get_data_value(data, "select_hotspots")
        raw_select_hotspots_json = get_data_value(data, "select_hotspots_json")
        raw_idr_features = get_data_value(data, "idr_features_json")
        raw_select_count = _count_select_hotspot_items(
            raw_select_hotspots_json, raw_select_hotspots
        )
        raw_idr_hotspot_count = _count_positive_idr_feature_tags(raw_idr_features)
        select_hotspots = normalize_select_hotspots(
            raw_select_hotspots,
            raw_select_hotspots_json,
            raw_idr_features,
        )
        is_hotspot_atom_mask, source_select, source_idr, source_geometry = (
            build_hotspot_atom_mask(
                atom_array=atom_array,
                binder_pn_unit_iid=data["binder_pn_unit"],
                select_hotspots=select_hotspots,
                idr_features_json=raw_idr_features,
                hotspot_max_distance=self.hotspot_max_distance,
            )
        )
        atom_array.set_annotation("is_hotspot_gt", is_hotspot_atom_mask)
        data["hotspot_debug"] = {
            "raw_select_hotspot_count": float(raw_select_count),
            "raw_idr_hotspot_count": float(raw_idr_hotspot_count),
            "failed_select_hotspots_parse": float(
                raw_select_count > 0 and source_select == 0.0
            ),
            "failed_idr_hotspot_parse": float(
                raw_idr_hotspot_count > 0 and source_idr == 0.0
            ),
            "fallback_geometry_used": float(source_geometry > 0.0),
            "hotspot_source_select": source_select,
            "hotspot_source_idr": source_idr,
            "hotspot_source_geometry": source_geometry,
            "hotspot_gt_atom_count": float(np.sum(is_hotspot_atom_mask)),
        }
        max_hotspots_to_keep = int(
            np.ceil(sum(is_hotspot_atom_mask) * self.max_hotspots_frac_to_provide)
        )
        if max_hotspots_to_keep == 0:
            ranked_logger.warning(
                "No hotspots found in the input data "
                f"for example_id={data.get('example_id', '<unknown>')} "
                f"(raw_select={raw_select_count}, raw_idr={raw_idr_hotspot_count}, "
                f"source_select={source_select}, source_idr={source_idr}, "
                f"source_geometry={source_geometry}, "
                f"crop_mode={crop_info.get('effective_crop_mode', '<none>')}, "
                f"crop_center_source={crop_info.get('crop_center_source', '<none>')}, "
                f"hotspot_total={crop_info.get('n_hotspot_tokens_total', '<none>')}, "
                f"hotspot_in_crop={crop_info.get('n_hotspot_tokens_in_crop', '<none>')}, "
                f"hotspot_preserved={crop_info.get('hotspot_preserved', '<none>')}, "
                f"binder_tokens={crop_info.get('binder_token_count', '<none>')}, "
                f"query_budget_if_full_binder={crop_info.get('query_budget_if_keep_full_binder', '<none>')}, "
                f"kept_full_binder={crop_info.get('kept_full_binder', '<none>')}, "
                f"disable_reason={crop_info.get('full_binder_disabled_reason', '<none>')})"
            )
            return data
        if is_validation and self.deterministic_validation:
            atom_array.is_atom_level_hotspot[is_hotspot_atom_mask] = True
            data["hotspot_debug"]["provided_hotspot_atom_count"] = float(
                np.sum(is_hotspot_atom_mask)
            )
            return data
        num_hotspots_to_keep = np.random.randint(0, max_hotspots_to_keep + 1)

        true_hotspot_indices = np.where(is_hotspot_atom_mask)[0]
        if num_hotspots_to_keep == 0:
            return data
        hotspots_to_provide = np.random.choice(
            true_hotspot_indices, size=num_hotspots_to_keep, replace=False
        )
        atom_array.is_atom_level_hotspot[hotspots_to_provide] = True
        data["hotspot_debug"]["provided_hotspot_atom_count"] = float(
            len(hotspots_to_provide)
        )

        return data


class AddIDRFeaturesFromMetadata(Transform):
    """
    Add IDR-specific 1D features from metadata JSON (e.g. idr_features_json).
    """

    def __init__(self, metadata_key: str = "idr_features_json"):
        self.metadata_key = metadata_key

    def check_input(self, data: dict[str, Any]) -> None:
        check_contains_keys(data, ["atom_array"])

    def forward(self, data: dict[str, Any]) -> dict[str, Any]:
        atom_array = data["atom_array"]
        L = atom_array.array_length()

        is_idr = np.zeros(L, dtype=np.float32)
        idr_score = np.zeros(L, dtype=np.float32)
        is_idr_anchor = np.zeros(L, dtype=np.float32)

        raw_json = get_data_value(data, self.metadata_key)
        if raw_json:
            try:
                features_map = _load_json_metadata_cached(
                    raw_json, self.metadata_key
                )
                if not isinstance(features_map, dict):
                    raise ValueError("metadata payload is not a dictionary")

                for i in range(L):
                    feat = None
                    for tag in _build_residue_tag_variants(atom_array, i):
                        feat = features_map.get(tag)
                        if feat is not None:
                            break
                    if feat is not None:
                        is_idr[i] = float(feat.get("is_idr", 0.0))
                        idr_score[i] = float(feat.get("idr_score", 0.0))
                        is_idr_anchor[i] = float(feat.get("is_idr_anchor", 0.0))
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning(f"Failed to parse or apply {self.metadata_key}: {e}")

        atom_array.set_annotation("is_idr", is_idr)
        atom_array.set_annotation("idr_score", idr_score)
        atom_array.set_annotation("is_idr_anchor", is_idr_anchor)

        return data


class PPIFullBinderCropSpatial(Transform):
    """Crop which keeps the entire binder chain, then crops spatially around the given interface.
    Args:
        crop_size (int): The maximum number of tokens to crop. Must be greater than 0.
        jitter_scale (float, optional): The scale of the jitter to apply to the crop center.
            This is to break ties between atoms with the same spatial distance. Defaults to 1e-3.
        crop_center_cutoff_distance (float, optional): The cutoff distance to consider for
            selecting crop centers. Measured in Angstroms. Defaults to 15.0.
        keep_uncropped_atom_array (bool, optional): Whether to keep the uncropped atom array in the data.
            If `True`, the uncropped atom array will be stored in the `crop_info` dictionary
            under the key `"atom_array"`. Defaults to `False`.
        force_crop (bool, optional): Whether to force crop even if the atom array is already small enough.
            Defaults to `False`.
        max_atoms_in_crop (int, optional): Maximum number of atoms allowed in a crop. If None, no resizing is performed.
            Defaults to None.
    """

    def __init__(
        self,
        crop_size: int,
        jitter_scale: float = 1e-3,
        crop_center_cutoff_distance: float = 15.0,
        keep_uncropped_atom_array: bool = False,
        force_crop: bool = False,
        max_atoms_in_crop: int | None = None,
        hotspot_max_distance: float | None = None,
        min_hotspot_tokens_in_crop: int = 1,
        max_crop_center_resample_attempts: int = 6,
        prefer_idr_anchor_when_no_hotspot: bool = True,
        require_valid_token_per_chain: bool = True,
        keep_full_binder: bool = True,
        max_binder_length: int | None = None,
        respect_full_binder_condition: bool = True,
        deterministic: bool = False,
    ):
        self.crop_size = crop_size
        self.jitter_scale = jitter_scale
        self.crop_center_cutoff_distance = crop_center_cutoff_distance
        self.keep_uncropped_atom_array = keep_uncropped_atom_array
        self.force_crop = force_crop
        self.max_atoms_in_crop = max_atoms_in_crop
        self.hotspot_max_distance = hotspot_max_distance
        self.min_hotspot_tokens_in_crop = min_hotspot_tokens_in_crop
        self.max_crop_center_resample_attempts = max_crop_center_resample_attempts
        self.prefer_idr_anchor_when_no_hotspot = prefer_idr_anchor_when_no_hotspot
        self.require_valid_token_per_chain = require_valid_token_per_chain
        self.keep_full_binder = keep_full_binder
        self.max_binder_length = max_binder_length
        self.respect_full_binder_condition = respect_full_binder_condition
        self.deterministic = deterministic

    def check_input(self, data: dict):
        check_contains_keys(data, ["atom_array"])
        check_is_instance(data, "atom_array", AtomArray)
        check_atom_array_annotation(data, ["pn_unit_iid", "atomize", "atom_id"])

    def forward(self, data: dict) -> dict:
        atom_array = data["atom_array"]

        if "query_pn_unit_iids" in data and data["query_pn_unit_iids"]:
            query_pn_units = []
            valid_iids = set(np.unique(atom_array.pn_unit_iid))
            for q_iid in data["query_pn_unit_iids"]:
                if q_iid in valid_iids:
                    query_pn_units.append(q_iid)
                elif q_iid.replace("_", "-") in valid_iids:
                    query_pn_units.append(q_iid.replace("_", "-"))
                elif q_iid.replace("-", "_") in valid_iids:
                    query_pn_units.append(q_iid.replace("-", "_"))
                else:
                    query_pn_units.append(q_iid)
            data["query_pn_unit_iids"] = query_pn_units
        else:
            query_pn_units = np.unique(atom_array.pn_unit_iid)
            ranked_logger.info(
                f"No query PN unit(s) provided for spatial crop. Randomly selecting from {query_pn_units}."
            )

        if "binder_pn_unit" not in data:
            raise ValueError("Data dict must contain 'binder_pn_unit' key.")

        # Normalize binder_pn_unit to match atom_array.pn_unit_iid format
        binder_iid = data["binder_pn_unit"]
        valid_iids = set(np.unique(atom_array.pn_unit_iid))
        if binder_iid not in valid_iids:
            binder_iid_dash = binder_iid.replace("_", "-")
            if binder_iid_dash in valid_iids:
                data["binder_pn_unit"] = binder_iid_dash
            else:
                binder_iid_under = binder_iid.replace("-", "_")
                if binder_iid_under in valid_iids:
                    data["binder_pn_unit"] = binder_iid_under

        keep_full_binder = self.keep_full_binder
        if self.respect_full_binder_condition:
            keep_full_binder = keep_full_binder and bool(
                data.get("conditions", {}).get("full_binder_crop", True)
            )

        crop_info = crop_spatial_keep_full_binder(
            atom_array=atom_array,
            query_pn_unit_iids=query_pn_units,
            binder_pn_unit_iid=data["binder_pn_unit"],
            select_hotspots=normalize_select_hotspots(
                get_data_value(data, "select_hotspots"),
                get_data_value(data, "select_hotspots_json"),
                get_data_value(data, "idr_features_json"),
            ),
            idr_features_json=get_data_value(data, "idr_features_json"),
            crop_size=self.crop_size,
            jitter_scale=self.jitter_scale,
            crop_center_cutoff_distance=self.crop_center_cutoff_distance,
            force_crop=self.force_crop,
            hotspot_max_distance=self.hotspot_max_distance,
            min_hotspot_tokens_in_crop=self.min_hotspot_tokens_in_crop,
            max_crop_center_resample_attempts=self.max_crop_center_resample_attempts,
            prefer_idr_anchor_when_no_hotspot=self.prefer_idr_anchor_when_no_hotspot,
            require_valid_token_per_chain=self.require_valid_token_per_chain,
            keep_full_binder=keep_full_binder,
            max_binder_length=self.max_binder_length,
            deterministic=self.deterministic,
        )
        crop_info = resize_crop_info_if_too_many_atoms(
            crop_info=crop_info,
            atom_array=atom_array,
            max_atoms=self.max_atoms_in_crop,
        )

        crop_info["example_id"] = str(data.get("example_id", "<unknown>"))
        crop_info["binder_pn_unit_iid"] = str(data.get("binder_pn_unit", "<unknown>"))

        if len(crop_info["crop_atom_idxs"]) == 0:
            raise ValueError(f"PPIFullBinderCropSpatial resulted in an empty crop for binder {data.get('binder_pn_unit')}.")

        if not crop_info.get("kept_full_binder", True) and os.getenv(
            "FOUNDRY_LOG_FULL_BINDER_CROP_DECISIONS", "0"
        ) == "1":
            ranked_logger.info(
                "[rank: 0] Auto-disabled full binder crop for "
                f"example_id={crop_info.get('example_id')} "
                f"(binder={crop_info.get('binder_pn_unit_iid')}, "
                f"binder_tokens={crop_info.get('binder_token_count')}, "
                f"crop_size={crop_info.get('crop_size')}, "
                f"query_budget_if_full_binder={crop_info.get('query_budget_if_keep_full_binder')}, "
                f"min_query_tokens_budget={crop_info.get('min_query_tokens_budget')}, "
                f"hotspot_total={crop_info.get('n_hotspot_tokens_total')}, "
                f"crop_mode={crop_info.get('effective_crop_mode')}, "
                f"reason={crop_info.get('full_binder_disabled_reason')})"
            )

        data["crop_info"] = {"type": self.__class__.__name__} | crop_info

        if self.keep_uncropped_atom_array:
            data["crop_info"]["atom_array"] = atom_array

        # Update data with cropped atom array
        data["atom_array"] = atom_array[crop_info["crop_atom_idxs"]]

        return data


def crop_spatial_keep_full_binder(
    atom_array: AtomArray,
    query_pn_unit_iids: list[str],
    binder_pn_unit_iid: str,
    select_hotspots: str | None,
    idr_features_json: str | dict[str, Any] | None,
    crop_size: int,
    jitter_scale: float = 1e-3,
    crop_center_cutoff_distance: float = 15.0,
    force_crop: bool = False,
    hotspot_max_distance: float | None = None,
    min_hotspot_tokens_in_crop: int = 1,
    max_crop_center_resample_attempts: int = 6,
    prefer_idr_anchor_when_no_hotspot: bool = True,
    require_valid_token_per_chain: bool = True,
    keep_full_binder: bool = True,
    max_binder_length: int | None = None,
    deterministic: bool = False,
) -> dict:
    """
    Crop spatial tokens around a given `crop_center` by keeping the entire binder chain, then taking nearest
    neighbors (with jitter) until reaching the `crop_size`.

    Args:
        - atom_array (AtomArray): The atom array to crop.
        - query_pn_unit_iids (list[str]): List of query polymer/non-polymer unit instance IDs.
        - binder_pn_unit_iid (str): The polymer/non-polymer unit instance ID corresponding to the binder.
        - crop_size (int): The maximum number of tokens to crop.
        - jitter_scale (float, optional): Scale of jitter to apply when calculating distances.
            Defaults to 1e-3.
        - crop_center_cutoff_distance (float, optional): Maximum distance from query units to
            consider for crop center. Defaults to 15.0 Angstroms.
        - force_crop (bool, optional): Whether to force crop even if the atom array is already small enough.
            Defaults to False.

    Returns:
        dict: A dictionary containing crop information, including:
            - requires_crop (bool): Whether cropping was necessary.
            - crop_center_atom_id (int or np.nan): ID of the atom chosen as crop center.
            - crop_center_atom_idx (int or np.nan): Index of the atom chosen as crop center.
            - crop_center_token_idx (int or np.nan): Index of the token containing the crop center.
            - crop_token_idxs (np.ndarray): Indices of tokens included in the crop.
            - crop_atom_idxs (np.ndarray): Indices of atoms included in the crop.

    Note:
        This function implements the spatial cropping procedure as described in AlphaFold 3 and AlphaFold 2 Multimer.

    References:
        - AF3 https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-024-07487-w/MediaObjects/41586_2024_7487_MOESM1_ESM.pdf
        - AF2 Multimer https://www.biorxiv.org/content/10.1101/2021.10.04.463034v2.full.pdf
    """
    if binder_pn_unit_iid not in query_pn_unit_iids:
        raise ValueError(
            f"Binder polymer/non-polymer unit instance ID '{binder_pn_unit_iid}' "
            f"not found in query polymer/non-polymer unit instance IDs: {query_pn_unit_iids}"
        )
    n_tokens = get_token_count(atom_array)
    requires_crop = n_tokens > crop_size

    # ... get binder information
    token_center_mask = _safe_token_center_mask(atom_array)
    binder_token_mask = atom_array[token_center_mask].pn_unit_iid == binder_pn_unit_iid
    binder_atom_mask = atom_array.pn_unit_iid == binder_pn_unit_iid
    n_binder_tokens = get_token_count(atom_array[binder_atom_mask])
    hotspot_atom_mask, _, _, _ = build_hotspot_atom_mask(
        atom_array=atom_array,
        binder_pn_unit_iid=binder_pn_unit_iid,
        select_hotspots=select_hotspots,
        idr_features_json=idr_features_json,
        hotspot_max_distance=hotspot_max_distance,
    )
    hotspot_token_mask = hotspot_atom_mask[get_token_starts(atom_array)]
    anchor_atom_mask = get_atom_mask_from_idr_features(
        atom_array=atom_array,
        raw_json=idr_features_json,
        feature_key="is_idr_anchor",
        binder_pn_unit_iid=binder_pn_unit_iid,
    )
    anchor_token_mask = anchor_atom_mask[get_token_starts(atom_array)]
    token_chain_ids = atom_array.chain_id[token_center_mask]
    token_coords = _safe_token_center_coords(atom_array, token_center_mask)
    valid_token_mask = np.isfinite(token_coords).all(axis=1)

    min_query_tokens_budget = max(min_hotspot_tokens_in_crop, crop_size // 8)
    query_budget_if_keep_full_binder = max(0, crop_size - n_binder_tokens)
    keep_full_binder_effective = bool(keep_full_binder)
    full_binder_disabled_reason = ""
    if not keep_full_binder_effective:
        full_binder_disabled_reason = "disabled_by_config_or_condition"
    elif max_binder_length is not None and n_binder_tokens >= max_binder_length:
        keep_full_binder_effective = False
        full_binder_disabled_reason = "binder_exceeds_max_binder_length"
    elif n_binder_tokens >= crop_size:
        keep_full_binder_effective = False
        full_binder_disabled_reason = "binder_exceeds_crop_size"
    elif (
        hotspot_token_mask.sum() > 0
        and query_budget_if_keep_full_binder < min_query_tokens_budget
    ):
        keep_full_binder_effective = False
        full_binder_disabled_reason = "insufficient_query_budget_for_hotspots"
    effective_crop_mode = (
        "spatial_prioritize_query_hotspots"
        if not keep_full_binder_effective
        else "spatial_keep_full_binder"
    )
    force_hotspot_center_optimization = hotspot_token_mask.sum() > 0

    if deterministic:
        jitter_scale = 0.0

    if force_crop or requires_crop:
        try:
            can_be_crop_center = get_spatial_crop_center(
                atom_array, query_pn_unit_iids, crop_center_cutoff_distance
            )
        except ValueError as exc:
            if "No crop center found!" not in str(exc):
                raise
            valid_coord_mask = np.isfinite(atom_array.coord).all(axis=1)
            query_atom_mask = np.isin(atom_array.pn_unit_iid, query_pn_unit_iids)
            can_be_crop_center = query_atom_mask & valid_coord_mask
            if not np.any(can_be_crop_center):
                can_be_crop_center = valid_coord_mask
            if not np.any(can_be_crop_center):
                can_be_crop_center = np.ones(len(atom_array), dtype=bool)
        preferred_crop_center_mask = get_preferred_crop_center_mask(
            atom_array=atom_array,
            can_be_crop_center=can_be_crop_center,
            binder_pn_unit_iid=binder_pn_unit_iid,
            select_hotspots=select_hotspots,
            idr_features_json=idr_features_json,
            prefer_idr_anchor_when_no_hotspot=prefer_idr_anchor_when_no_hotspot,
        )
        crop_center_atom_id = np.nan
        crop_center_atom_idx = np.nan
        crop_center_token_idx = np.nan
        is_token_in_crop = np.zeros(len(token_coords), dtype=bool)
        is_atom_in_crop = np.zeros(len(atom_array), dtype=bool)
        n_hotspot_tokens_in_crop = 0
        n_anchor_tokens_in_crop = 0
        crop_center_source = "fallback"

        def _sample_crop_for_atom_id(sampled_atom_id: int | np.integer) -> tuple:
            sampled_atom_idx = atom_id_to_atom_idx(atom_array, sampled_atom_id)
            sampled_token_idx = atom_id_to_token_idx(atom_array, sampled_atom_id)
            if not valid_token_mask[sampled_token_idx]:
                # Fallback to contiguous 1D sequence crop for this chain if the center has no valid coordinates
                target_size = (
                    max(0, crop_size - n_binder_tokens)
                    if keep_full_binder_effective
                    else crop_size
                )
                sampled_token_mask = np.zeros(len(token_coords), dtype=bool)
                if target_size > 0:
                    sampled_chain_id = token_chain_ids[sampled_token_idx]
                    chain_token_idxs = np.where(token_chain_ids == sampled_chain_id)[0]
                    if len(chain_token_idxs) > 0:
                        pos_in_chain = np.where(chain_token_idxs == sampled_token_idx)[0]
                        if len(pos_in_chain) > 0:
                            pos = pos_in_chain[0]
                            start_pos = max(0, pos - target_size // 2)
                            end_pos = min(len(chain_token_idxs), start_pos + target_size)
                            start_pos = max(0, end_pos - target_size)
                            sampled_token_mask[chain_token_idxs[start_pos:end_pos]] = True

                if keep_full_binder_effective:
                    # Do not exclude binder here; it will be added back anyway.
                    sampled_token_mask = sampled_token_mask & ~binder_token_mask
            elif keep_full_binder_effective and crop_size - n_binder_tokens > 0:
                sampled_token_mask = get_spatial_crop_excluding_mask(
                    token_coords,
                    sampled_token_idx,
                    crop_size=crop_size - n_binder_tokens,
                    mask_to_exclude=binder_token_mask,
                    jitter_scale=jitter_scale,
                )
            elif not keep_full_binder_effective:
                sampled_token_mask = get_spatial_crop_excluding_mask(
                    token_coords,
                    sampled_token_idx,
                    crop_size=crop_size,
                    mask_to_exclude=np.zeros_like(binder_token_mask, dtype=bool),
                    jitter_scale=jitter_scale,
                )
            else:
                sampled_token_mask = np.zeros(len(token_coords), dtype=bool)
            sampled_atom_mask = spread_token_wise(atom_array, sampled_token_mask)
            if keep_full_binder_effective:
                sampled_token_mask = sampled_token_mask | binder_token_mask
                sampled_atom_mask = sampled_atom_mask | binder_atom_mask
            if not np.any(sampled_atom_mask):
                if np.any(binder_atom_mask):
                    sampled_token_mask = binder_token_mask.copy()
                    sampled_atom_mask = binder_atom_mask.copy()
                else:
                    sampled_token_mask = np.zeros(len(token_coords), dtype=bool)
                    sampled_token_mask[int(sampled_token_idx)] = True
                    sampled_atom_mask = np.zeros(len(atom_array), dtype=bool)
                    sampled_atom_mask[int(sampled_atom_idx)] = True
            hotspot_count = int(np.sum(sampled_token_mask & hotspot_token_mask))
            anchor_count = int(np.sum(sampled_token_mask & anchor_token_mask))
            return (
                sampled_atom_id,
                sampled_atom_idx,
                sampled_token_idx,
                sampled_token_mask,
                sampled_atom_mask,
                hotspot_count,
                anchor_count,
            )

        def _sample_crop(candidate_mask: np.ndarray) -> tuple:
            sampled_atom_id = np.random.choice(atom_array[candidate_mask].atom_id)
            return _sample_crop_for_atom_id(sampled_atom_id)

        found_valid_crop = False
        def _has_valid_tokens_per_chain(token_mask: np.ndarray) -> bool:
            if not require_valid_token_per_chain:
                return True
            included_chain_ids = np.unique(token_chain_ids[token_mask])
            for cid in included_chain_ids:
                chain_mask = token_chain_ids == cid
                if not np.any(valid_token_mask & token_mask & chain_mask):
                    return False
            return True

        def _pick_deterministic_crop(candidate_mask: np.ndarray) -> tuple:
            candidate_atom_ids = np.unique(atom_array[candidate_mask].atom_id)
            best_result = None
            best_score = None
            for sampled_atom_id in np.sort(candidate_atom_ids):
                result = _sample_crop_for_atom_id(sampled_atom_id)
                token_mask = result[3]
                hotspot_count = result[5]
                anchor_count = result[6]
                has_valid_per_chain = _has_valid_tokens_per_chain(token_mask)
                has_required_hotspots = hotspot_token_mask.sum() == 0 or (
                    hotspot_count >= min_hotspot_tokens_in_crop
                )
                score = (
                    int(has_valid_per_chain),
                    int(has_required_hotspots),
                    hotspot_count,
                    anchor_count,
                    -int(result[1]),
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best_result = result
            return best_result

        if np.any(preferred_crop_center_mask):
            if deterministic or force_hotspot_center_optimization:
                result = _pick_deterministic_crop(preferred_crop_center_mask)
                if result is not None:
                    (
                        crop_center_atom_id,
                        crop_center_atom_idx,
                        crop_center_token_idx,
                        is_token_in_crop,
                        is_atom_in_crop,
                        n_hotspot_tokens_in_crop,
                        n_anchor_tokens_in_crop,
                    ) = result
                    has_required_hotspots = hotspot_token_mask.sum() == 0 or (
                        n_hotspot_tokens_in_crop >= min_hotspot_tokens_in_crop
                    )
                    has_valid_per_chain = _has_valid_tokens_per_chain(is_token_in_crop)
                    if has_required_hotspots and has_valid_per_chain:
                        found_valid_crop = True
            else:
                for _ in range(max_crop_center_resample_attempts):
                    (
                        crop_center_atom_id,
                        crop_center_atom_idx,
                        crop_center_token_idx,
                        is_token_in_crop,
                        is_atom_in_crop,
                        n_hotspot_tokens_in_crop,
                        n_anchor_tokens_in_crop,
                    ) = _sample_crop(preferred_crop_center_mask)
                    # Require hotspot tokens if available, and at least one valid token per included chain to reduce NaNs
                    has_required_hotspots = hotspot_token_mask.sum() == 0 or (
                        n_hotspot_tokens_in_crop >= min_hotspot_tokens_in_crop
                    )
                    has_valid_per_chain = _has_valid_tokens_per_chain(is_token_in_crop)
                    if has_required_hotspots and has_valid_per_chain:
                        found_valid_crop = True
                        break
            crop_center_source = "preferred"

        if (
            not found_valid_crop
            and hotspot_token_mask.sum() > 0
            and anchor_atom_mask.any()
        ):
            invalid_coord_mask = ~np.isfinite(atom_array.coord).all(axis=1)
            anchor_crop_center_mask = (can_be_crop_center | invalid_coord_mask) & anchor_atom_mask
            if np.any(anchor_crop_center_mask):
                if deterministic or force_hotspot_center_optimization:
                    result = _pick_deterministic_crop(anchor_crop_center_mask)
                else:
                    result = _sample_crop(anchor_crop_center_mask)
                (
                    crop_center_atom_id,
                    crop_center_atom_idx,
                    crop_center_token_idx,
                    is_token_in_crop,
                    is_atom_in_crop,
                    n_hotspot_tokens_in_crop,
                    n_anchor_tokens_in_crop,
                ) = result
                if _has_valid_tokens_per_chain(is_token_in_crop):
                    found_valid_crop = True
                    crop_center_source = "anchor_fallback"

        if not found_valid_crop:
            fallback_mask = preferred_crop_center_mask if np.any(preferred_crop_center_mask) else can_be_crop_center
            if not np.any(fallback_mask):
                fallback_mask = np.ones(len(atom_array), dtype=bool)
            if deterministic or force_hotspot_center_optimization:
                result = _pick_deterministic_crop(fallback_mask)
            else:
                result = _sample_crop(fallback_mask)
            (
                crop_center_atom_id,
                crop_center_atom_idx,
                crop_center_token_idx,
                is_token_in_crop,
                is_atom_in_crop,
                n_hotspot_tokens_in_crop,
                n_anchor_tokens_in_crop,
            ) = result
            crop_center_source = "fallback"
    else:
        # ... no need to crop since the atom array is already small enough
        crop_center_atom_id = np.nan
        crop_center_atom_idx = np.nan
        crop_center_token_idx = np.nan
        is_atom_in_crop = np.ones(len(atom_array), dtype=bool)
        is_token_in_crop = np.ones(n_tokens, dtype=bool)
        n_hotspot_tokens_in_crop = int(np.sum(is_token_in_crop & hotspot_token_mask))
        n_anchor_tokens_in_crop = int(np.sum(is_token_in_crop & anchor_token_mask))
        crop_center_source = "uncropped"

    crop_token_idxs = np.where(is_token_in_crop)[0]
    crop_atom_idxs = np.where(is_atom_in_crop)[0]
    hotspot_token_local_idxs = np.where(hotspot_token_mask[is_token_in_crop])[0]
    hotspot_atom_local_idxs = np.where(hotspot_atom_mask[is_atom_in_crop])[0]

    return {
        "requires_crop": requires_crop,  # whether cropping was necessary
        "crop_center_atom_id": crop_center_atom_id,  # atom_id of crop center
        "crop_center_atom_idx": crop_center_atom_idx,  # atom_idx of crop center
        "crop_center_token_idx": crop_center_token_idx,  # token_idx of crop center
        "crop_token_idxs": crop_token_idxs,  # token_idxs in crop
        "crop_atom_idxs": crop_atom_idxs,  # atom_idxs in crop
        "crop_center_source": crop_center_source,
        "crop_size": int(crop_size),
        "binder_token_count": int(n_binder_tokens),
        "query_budget_if_keep_full_binder": int(query_budget_if_keep_full_binder),
        "min_query_tokens_budget": int(min_query_tokens_budget),
        "kept_full_binder": bool(keep_full_binder_effective),
        "full_binder_disabled_reason": full_binder_disabled_reason,
        "effective_crop_mode": effective_crop_mode,
        "n_hotspot_tokens_total": int(hotspot_token_mask.sum()),
        "n_hotspot_tokens_in_crop": int(n_hotspot_tokens_in_crop),
        "hotspot_preserved": float(
            hotspot_token_mask.sum() == 0
            or n_hotspot_tokens_in_crop >= min_hotspot_tokens_in_crop
        ),
        "hotspot_token_idxs_in_crop": hotspot_token_local_idxs.tolist(),
        "hotspot_atom_idxs_in_crop": hotspot_atom_local_idxs.tolist(),
        "n_anchor_tokens_total": int(anchor_token_mask.sum()),
        "n_anchor_tokens_in_crop": int(n_anchor_tokens_in_crop),
        "anchor_preserved": float(
            anchor_token_mask.sum() == 0 or n_anchor_tokens_in_crop > 0
        ),
    }


def get_spatial_crop_excluding_mask(
    coord: np.ndarray,
    crop_center_idx: int,
    crop_size: int,
    mask_to_exclude: np.ndarray,
    jitter_scale: float = 1e-3,
) -> np.ndarray:
    """
    Crop spatial tokens around a given `crop_center`, keeping nearest neighbors (with jitter) and excluding atoms in a
    specified mask, until reaching the `crop_size`.

    Args:
        coord (np.ndarray): A 2D numpy array of shape (N, 3) representing the 3D token-level coordinates.
            Coordinates are expected to be in Angstroms.
        crop_center_idx (int): The index of the token to be used as the center of the crop.
        crop_size (int): The number of nearest neighbors to include in the crop.
        mask_to_exclude (siwnp.ndarray): A mask indicating atoms to be excluded from the crop.
        jitter_scale (float): The scale of the jitter to add to the coordinates.

    Returns:
        crop_mask (np.ndarray): A boolean mask of shape (N,) where True indicates that the token is within the crop.

    """
    assert_that(coord.ndim).is_equal_to(2)
    assert_that(coord.shape[1]).is_equal_to(3)
    assert_that(crop_center_idx).is_less_than(coord.shape[0])
    assert_that(crop_size).is_greater_than(0)
    assert_that(jitter_scale).is_greater_than_or_equal_to(0)

    # Add small jitter to coordinates to break ties
    if jitter_scale > 0:
        coord = coord + np.random.normal(scale=jitter_scale, size=coord.shape)

    # ... get query center
    query_center = coord[crop_center_idx]

    # ... extract a mask for valid coordinates (i.e. no `nan`'s, which indicate unknown token centers)
    #     including including unoccupied tokens in the crop
    is_valid = np.isfinite(coord).all(axis=1)

    # ... exclude the specified pn_unit
    is_valid = is_valid & ~mask_to_exclude

    # ... build a KDTree for efficient querying, excluding invalid coordinates
    tree = KDTree(coord[is_valid])

    # ... query the `crop_size` nearest neighbors of the crop center
    _, nearest_neighbor_idxs = tree.query(query_center, k=crop_size, p=2)
    # ... filter out missing neighbours (index equal to `tree.n`)
    nearest_neighbor_idxs = nearest_neighbor_idxs[nearest_neighbor_idxs < tree.n]

    # ... crop mask is True for the `crop_size` nearest neighbors of the crop center
    crop_mask = np.zeros(coord.shape[0], dtype=bool)
    is_valid_and_in_crop_idxs = np.where(is_valid)[0][nearest_neighbor_idxs]
    crop_mask[is_valid_and_in_crop_idxs] = True

    return crop_mask
