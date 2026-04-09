from __future__ import annotations

from pathlib import Path
import re
import yaml

ROOT = Path(__file__).resolve().parent
LABEL_DIR = ROOT / "train_dataset" / "labels"
CLASSES_TXT = ROOT / "classes.txt"
DATASET_YAML = ROOT / "dataset.yaml"


def load_class_names() -> list[str]:
    if CLASSES_TXT.exists():
        names = [line.strip() for line in CLASSES_TXT.read_text(encoding="utf-8").splitlines() if line.strip()]
        if names:
            return names

    if DATASET_YAML.exists():
        data = yaml.safe_load(DATASET_YAML.read_text(encoding="utf-8")) or {}
        names = data.get("names", {})
        if isinstance(names, dict):
            # Keep index order for numeric keys in yaml dict.
            result = []
            for k in sorted(names.keys(), key=lambda x: int(x)):
                result.append(str(names[k]))
            if result:
                return result
        if isinstance(names, list) and names:
            return [str(x) for x in names]

    raise RuntimeError("No class names found in classes.txt or dataset.yaml")


def build_merge_map(class_names: list[str]) -> dict[int, int]:
    short_ids = set()
    long_ids = set()
    for idx, name in enumerate(class_names):
        label = name.strip()
        if label.endswith("短"):
            short_ids.add(idx)
        elif label.endswith("长"):
            long_ids.add(idx)

    if not short_ids or not long_ids:
        raise RuntimeError(
            f"Cannot infer both groups from class names: {class_names}. "
            "Need labels ending with '短' and '长'."
        )

    overlap = short_ids & long_ids
    if overlap:
        raise RuntimeError(f"Class ids overlap in short/long groups: {sorted(overlap)}")

    return {i: (0 if i in short_ids else 1 if i in long_ids else -1) for i in range(len(class_names))}


def remap_label_files(remap: dict[int, int]) -> tuple[int, int]:
    changed_files = 0
    changed_lines = 0

    if not LABEL_DIR.exists():
        raise RuntimeError(f"Label directory not found: {LABEL_DIR}")

    for label_file in sorted(LABEL_DIR.glob("*.txt")):
        original_lines = label_file.read_text(encoding="utf-8").splitlines()
        new_lines = []
        file_changed = False

        for line in original_lines:
            s = line.strip()
            if not s:
                new_lines.append(line)
                continue

            parts = s.split()
            if not parts:
                new_lines.append(line)
                continue

            if not re.fullmatch(r"\d+", parts[0]):
                new_lines.append(line)
                continue

            old_id = int(parts[0])
            if old_id not in remap or remap[old_id] == -1:
                raise RuntimeError(f"Unknown class id {old_id} in {label_file}")

            new_id = remap[old_id]
            if new_id != old_id:
                parts[0] = str(new_id)
                file_changed = True
                changed_lines += 1

            new_lines.append(" ".join(parts))

        if file_changed:
            label_file.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            changed_files += 1

    return changed_files, changed_lines


def update_dataset_yaml() -> None:
    if not DATASET_YAML.exists():
        return

    data = yaml.safe_load(DATASET_YAML.read_text(encoding="utf-8")) or {}
    data["names"] = {0: "短", 1: "长"}
    data["nc"] = 2
    DATASET_YAML.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def update_classes_txt() -> None:
    CLASSES_TXT.write_text("短\n长\n", encoding="utf-8")


def remove_cache_files() -> int:
    removed = 0
    for cache_file in ROOT.rglob("*.cache"):
        cache_file.unlink(missing_ok=True)
        removed += 1
    return removed


def main() -> None:
    class_names = load_class_names()
    remap = build_merge_map(class_names)
    changed_files, changed_lines = remap_label_files(remap)
    update_dataset_yaml()
    update_classes_txt()
    removed_caches = remove_cache_files()

    print("Aggregation finished")
    print(f"Class names source count: {len(class_names)}")
    print(f"Changed label files: {changed_files}")
    print(f"Changed label lines: {changed_lines}")
    print(f"Removed cache files: {removed_caches}")
    print("New classes: 0=短, 1=长")


if __name__ == "__main__":
    main()
