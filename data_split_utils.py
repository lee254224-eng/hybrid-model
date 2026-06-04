from __future__ import annotations

import json
import os
import shutil

import numpy as np


def format_file_list(paths: list[str]) -> str:
    return ", ".join(os.path.basename(path) for path in paths)


def print_shared_split_status(split_paths: dict[str, object], label: str) -> None:
    manifest_path = split_paths.get("shared_manifest_path", "./datasets/split_manifest.json")
    if split_paths["reused_existing_split"]:
        print(
            f"[{label}][shared split] Reusing existing split from {manifest_path} "
            f"(seed={split_paths['split_seed']}); no new split created."
        )
    else:
        print(
            f"[{label}][shared split] Created new split and saved to {manifest_path} "
            f"(seed={split_paths['split_seed']})."
        )
    print(
        f"[{label}][shared split] train={len(split_paths['train'])}, "
        f"val={len(split_paths['val'])}, test={len(split_paths['test'])}"
    )
    print(f"[{label}][shared split] exported test files -> {split_paths['exported_test_dir']}")


def split_file_paths(paths: list[str], seed: int) -> dict[str, list[str]]:
    if len(paths) < 3:
        raise RuntimeError("At least 3 candidate files are required for train/val/test split")

    shuffled = list(sorted(paths))
    rng = np.random.default_rng(seed)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(n_total * 0.7)
    n_val = int(n_total * 0.2)
    n_test = n_total - n_train - n_val

    if n_train == 0:
        n_train = 1
        n_test -= 1

    if n_val == 0:
        n_val = 1
        if n_train > n_test and n_train > 1:
            n_train -= 1
        else:
            n_test -= 1

    train_paths = shuffled[:n_train]
    val_paths = shuffled[n_train:n_train + n_val]
    test_paths = shuffled[n_train + n_val:]

    if not train_paths or not val_paths or not test_paths:
        raise RuntimeError(
            f"Invalid split produced: train={len(train_paths)}, "
            f"val={len(val_paths)}, test={len(test_paths)}"
        )

    return {
        "all": shuffled,
        "train": train_paths,
        "val": val_paths,
        "test": test_paths,
    }


def export_test_split(paths: list[str], seed: int, out_dir: str = "./datasets/test") -> str:
    os.makedirs(out_dir, exist_ok=True)

    for name in os.listdir(out_dir):
        path = os.path.join(out_dir, name)
        if os.path.isfile(path):
            os.remove(path)

    exported = []
    for src in paths:
        dst = os.path.join(out_dir, os.path.basename(src))
        shutil.copy2(src, dst)
        exported.append(os.path.basename(dst))

    manifest_path = os.path.join(out_dir, "split_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": int(seed),
                "test_file_count": int(len(paths)),
                "test_files": exported,
                "source_paths": paths,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    return out_dir


def _load_existing_split(shared_manifest_path: str) -> dict[str, object] | None:
    if not os.path.exists(shared_manifest_path):
        return None

    with open(shared_manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    required_keys = {"candidate_files", "train_files", "val_files", "test_files"}
    if not required_keys.issubset(data):
        return None
    return data


def prepare_shared_split(
    candidate_paths: list[str],
    seed: int,
    shared_manifest_path: str = "./datasets/split_manifest.json",
    test_out_dir: str = "./datasets/test",
) -> dict[str, object]:
    candidate_sorted = list(sorted(candidate_paths))
    existing = _load_existing_split(shared_manifest_path)

    if existing is not None and sorted(existing["candidate_files"]) == candidate_sorted:
        split_paths = {
            "all": list(existing["candidate_files"]),
            "train": list(existing["train_files"]),
            "val": list(existing["val_files"]),
            "test": list(existing["test_files"]),
            "reused_existing_split": True,
            "split_seed": int(existing.get("seed", seed)),
        }
    else:
        split_paths = split_file_paths(candidate_paths, seed)
        split_paths["reused_existing_split"] = False
        split_paths["split_seed"] = int(seed)

    manifest_dir = os.path.dirname(os.path.abspath(shared_manifest_path)) or "."
    os.makedirs(manifest_dir, exist_ok=True)
    with open(shared_manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": int(split_paths["split_seed"]),
                "candidate_files": split_paths["all"],
                "train_files": split_paths["train"],
                "val_files": split_paths["val"],
                "test_files": split_paths["test"],
                "train_file_count": int(len(split_paths["train"])),
                "val_file_count": int(len(split_paths["val"])),
                "test_file_count": int(len(split_paths["test"])),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    exported_test_dir = export_test_split(
        split_paths["test"], int(split_paths["split_seed"]), out_dir=test_out_dir
    )
    split_paths["shared_manifest_path"] = shared_manifest_path
    split_paths["exported_test_dir"] = exported_test_dir
    return split_paths
