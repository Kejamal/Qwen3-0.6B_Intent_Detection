import argparse
import json
import os
from typing import Dict, List

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import AppConfig


def resolve_infer_dtype(cfg: AppConfig) -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    if cfg.model.use_bf16:
        return torch.bfloat16
    if cfg.model.use_fp16:
        return torch.float16
    return torch.float32


def resolve_base_model_path(cfg: AppConfig) -> str:
    local_model_path = "./Qwen/Qwen3-0.6B"
    if os.path.isdir(local_model_path):
        return local_model_path
    return cfg.model.model_name


def load_label_maps(labels_json_path: str):
    with open(labels_json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    label2id = payload["label2id"]
    id2label = {int(k): v for k, v in payload["id2label"].items()}
    return label2id, id2label


def load_model_and_tokenizer(
    cfg: AppConfig,
    adapter_path: str,
    labels_json_path: str,
):
    _, id2label = load_label_maps(labels_json_path)
    label2id = {v: k for k, v in id2label.items()}
    num_labels = len(id2label)

    base_model_path = resolve_base_model_path(cfg)
    local_base = os.path.isdir(base_model_path)

    tokenizer_path = adapter_path if os.path.isdir(adapter_path) else base_model_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        trust_remote_code=cfg.model.trust_remote_code,
        local_files_only=os.path.isdir(tokenizer_path),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        trust_remote_code=cfg.model.trust_remote_code,
        torch_dtype=resolve_infer_dtype(cfg),
        local_files_only=local_base,
    )
    base_model.config.pad_token_id = tokenizer.pad_token_id

    model = PeftModel.from_pretrained(base_model, adapter_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return model, tokenizer, id2label, device


def predict_texts(
    model,
    tokenizer,
    texts: List[str],
    id2label: Dict[int, str],
    device: str,
    max_length: int,
    top_k: int,
):
    encodings = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**encodings)
        probs = torch.softmax(outputs.logits, dim=-1)

    k = min(top_k, probs.shape[-1])
    top_probs, top_ids = torch.topk(probs, k=k, dim=-1)

    results = []
    for i, text in enumerate(texts):
        pred_id = int(top_ids[i, 0].item())
        pred_prob = float(top_probs[i, 0].item())
        topk_items = []
        for j in range(k):
            label_id = int(top_ids[i, j].item())
            topk_items.append(
                {
                    "label_id": label_id,
                    "intent": id2label.get(label_id, f"intent_{label_id}"),
                    "score": float(top_probs[i, j].item()),
                }
            )
        results.append(
            {
                "text": text,
                "pred_label_id": pred_id,
                "pred_intent": id2label.get(pred_id, f"intent_{pred_id}"),
                "confidence": pred_prob,
                "top_k": topk_items,
            }
        )
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen3 LoRA intent inference")
    parser.add_argument(
        "--adapter_path",
        type=str,
        default="./outputs/qwen3_intent_lora/best",
        help="LoRA adapter path saved by train.py",
    )
    parser.add_argument(
        "--labels_json",
        type=str,
        default="./artifacts/labels.json",
        help="Path to labels.json",
    )
    parser.add_argument(
        "--text",
        type=str,
        default="",
        help="Single text for inference",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default="",
        help="Batch file path (one text per line)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="",
        help="Optional output jsonl path for batch mode",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=3,
        help="Top-k intents to return",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="Max sequence length",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = AppConfig()

    if not os.path.isdir(args.adapter_path):
        raise FileNotFoundError(f"Adapter path not found: {args.adapter_path}")
    if not os.path.isfile(args.labels_json):
        raise FileNotFoundError(f"labels.json not found: {args.labels_json}")

    model, tokenizer, id2label, device = load_model_and_tokenizer(
        cfg=cfg,
        adapter_path=args.adapter_path,
        labels_json_path=args.labels_json,
    )

    texts: List[str] = []
    if args.text.strip():
        texts.append(args.text.strip())
    if args.input_file.strip():
        with open(args.input_file, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines()]
        texts.extend([line for line in lines if line])

    if not texts:
        raise ValueError("Please provide --text or --input_file")

    results = predict_texts(
        model=model,
        tokenizer=tokenizer,
        texts=texts,
        id2label=id2label,
        device=device,
        max_length=args.max_length,
        top_k=args.top_k,
    )

    for item in results:
        print(json.dumps(item, ensure_ascii=False))

    if args.output_file.strip():
        with open(args.output_file, "w", encoding="utf-8") as f:
            for item in results:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Saved predictions to: {args.output_file}")


if __name__ == "__main__":
    main()
