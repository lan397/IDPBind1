import argparse
from pathlib import Path

import torch


REQUIRED_TOP_LEVEL_KEYS = {
    "current_epoch",
    "global_step",
    "model",
    "optimizer",
    "scheduler_cfg",
    "train_cfg",
}


def load_ckpt(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def summarize(ckpt: dict) -> dict:
    info = {
        "top_level_keys": sorted(list(ckpt.keys())),
        "missing_required_keys": sorted(list(REQUIRED_TOP_LEVEL_KEYS - set(ckpt.keys()))),
        "extra_top_level_keys": sorted(list(set(ckpt.keys()) - REQUIRED_TOP_LEVEL_KEYS)),
        "model_type": type(ckpt.get("model")).__name__,
        "train_cfg_type": type(ckpt.get("train_cfg")).__name__,
    }
    model = ckpt.get("model")
    if isinstance(model, dict):
        info["model_num_keys"] = len(model)
        info["model_key_prefixes"] = sorted(
            {k.split(".")[0] for k in list(model.keys())[:500]}
        )
    return info


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check that a finetuned checkpoint is compatible with Foundry/RFD3 inference loading.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("checkpoints/rfd3_latest.ckpt"),
        help="Reference checkpoint path (default: checkpoints/rfd3_latest.ckpt)",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        required=True,
        help="Candidate finetuned checkpoint path (e.g., run_*/ckpt/epoch-XXXX.ckpt)",
    )
    args = parser.parse_args()

    ref = load_ckpt(args.reference)
    cand = load_ckpt(args.candidate)

    ref_info = summarize(ref)
    cand_info = summarize(cand)

    print("== Reference summary ==")
    for k, v in ref_info.items():
        print(f"{k}: {v}")

    print("\n== Candidate summary ==")
    for k, v in cand_info.items():
        print(f"{k}: {v}")

    if cand_info["missing_required_keys"]:
        raise SystemExit(
            "Candidate checkpoint is missing required top-level keys: "
            + ", ".join(cand_info["missing_required_keys"])
        )

    if not isinstance(cand.get("model"), dict):
        raise SystemExit("Candidate ckpt['model'] is not a dict; unexpected format.")

    if not isinstance(ref.get("model"), dict):
        raise SystemExit("Reference ckpt['model'] is not a dict; unexpected format.")

    ref_model_keys = set(ref["model"].keys())
    cand_model_keys = set(cand["model"].keys())

    missing_in_candidate = sorted(list(ref_model_keys - cand_model_keys))
    extra_in_candidate = sorted(list(cand_model_keys - ref_model_keys))

    print("\n== Model key diff (reference vs candidate) ==")
    print(f"Missing in candidate: {len(missing_in_candidate)}")
    if missing_in_candidate:
        print("First 30 missing keys:")
        for k in missing_in_candidate[:30]:
            print(k)
    print(f"Extra in candidate: {len(extra_in_candidate)}")
    if extra_in_candidate:
        print("First 30 extra keys:")
        for k in extra_in_candidate[:30]:
            print(k)

    print("\nOK: Candidate checkpoint has Foundry/RFD3 top-level structure.")


if __name__ == "__main__":
    main()

