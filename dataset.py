# dataset.py
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datasets import Dataset, DatasetDict

DEFAULT_EXPECTED_SPLIT_SIZES = {
    "train": 8622,
    "valid": 1540,
    "test": 3080,
}
DEFAULT_EXPECTED_NUM_LABELS = 77


@dataclass
class DatasetArtifacts:
    dataset_dict: DatasetDict
    label2id: Dict[str, int]
    id2label: Dict[int, str]


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_intent_name(turn: Dict[str, Any]) -> str:
    # Expected format: turn["label"]["DEFAULT_DOMAIN"] = {"card_arrival": {}}
    domain_obj = turn.get("label", {}).get("DEFAULT_DOMAIN", {})
    if not domain_obj:
        raise ValueError(f"Missing intent name in turn: {turn}")
    return next(iter(domain_obj.keys()))


def _flatten_split(
    split_name: str,
    raw_obj: Dict[str, Any],
    strict: bool = True,
    expected_size: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[int, str]]:
    rows: List[Dict[str, Any]] = []
    id2label_in_split: Dict[int, str] = {}

    for dialog_id, dialog in raw_obj.items():
        turns = dialog.get("turns", [])
        for turn in turns:
            # Keep user turns for intent classification
            if turn.get("role") != "user":
                continue

            text = (turn.get("text") or "").strip()
            if not text:
                continue

            label_id = turn.get("extra_info", {}).get("intent_label")
            if label_id is None:
                raise ValueError(f"Missing intent_label in dialog={dialog_id}, turn={turn}")
            if not isinstance(label_id, int):
                raise TypeError(f"intent_label must be int, got {type(label_id)} in dialog={dialog_id}")

            intent_name = _extract_intent_name(turn)

            # Ensure one id maps to one stable intent name
            if label_id in id2label_in_split and id2label_in_split[label_id] != intent_name:
                raise ValueError(
                    f"Inconsistent mapping in {split_name}: "
                    f"id={label_id}, {id2label_in_split[label_id]} vs {intent_name}"
                )
            id2label_in_split[label_id] = intent_name

            rows.append(
                {
                    "text": text,
                    "label": label_id,
                    "intent": intent_name,  # readable label for debugging/analysis
                    "dialog_id": dialog_id,
                    "turn_id": turn.get("turn_id", -1),
                }
            )

    if strict and expected_size is not None:
        expected = expected_size
        actual = len(rows)
        if actual != expected:
            raise ValueError(f"{split_name} size mismatch: expected={expected}, actual={actual}")

    return rows, id2label_in_split


def _merge_id2label(split_maps: List[Dict[int, str]]) -> Dict[int, str]:
    merged: Dict[int, str] = {}
    for m in split_maps:
        for k, v in m.items():
            if k in merged and merged[k] != v:
                raise ValueError(f"Label conflict across splits: id={k}, {merged[k]} vs {v}")
            merged[k] = v
    return merged


def build_dataset(
    train_path: str,
    valid_path: str,
    test_path: str,
    strict: bool = True,
    expected_split_sizes: Optional[Dict[str, int]] = None,
    expected_num_labels: Optional[int] = None,
) -> DatasetArtifacts:
    split_size_map = expected_split_sizes or DEFAULT_EXPECTED_SPLIT_SIZES
    target_num_labels = expected_num_labels or DEFAULT_EXPECTED_NUM_LABELS

    train_raw = _load_json(train_path)
    valid_raw = _load_json(valid_path)
    test_raw = _load_json(test_path)

    train_rows, train_map = _flatten_split(
        "train", train_raw, strict=strict, expected_size=split_size_map.get("train")
    )
    valid_rows, valid_map = _flatten_split(
        "valid", valid_raw, strict=strict, expected_size=split_size_map.get("valid")
    )
    test_rows, test_map = _flatten_split(
        "test", test_raw, strict=strict, expected_size=split_size_map.get("test")
    )

    id2label = _merge_id2label([train_map, valid_map, test_map])

    if strict and len(id2label) != target_num_labels:
        raise ValueError(
            f"num_labels mismatch: expected={target_num_labels}, actual={len(id2label)}"
        )

    label2id = {intent_name: label_id for label_id, intent_name in id2label.items()}

    dataset_dict = DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "valid": Dataset.from_list(valid_rows),
            "test": Dataset.from_list(test_rows),
        }
    )

    return DatasetArtifacts(
        dataset_dict=dataset_dict,
        label2id=label2id,
        id2label=id2label,
    )


def save_label_maps(label2id: Dict[str, int], id2label: Dict[int, str], out_path: str) -> None:
    payload = {
        "label2id": label2id,
        "id2label": {str(k): v for k, v in id2label.items()},
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def tokenize_function(examples, tokenizer, max_length: int = 128):
    encoded = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
    )
    encoded["labels"] = examples["label"]
    return encoded


if __name__ == "__main__":
    artifacts = build_dataset(
        train_path="./data/train.json",
        valid_path="./data/valid.json",
        test_path="./data/test.json",
        strict=True,
    )

    save_label_maps(
        artifacts.label2id,
        artifacts.id2label,
        "./artifacts/labels.json",
    )

    print(artifacts.dataset_dict)
    print(f"num_labels={len(artifacts.id2label)}")
