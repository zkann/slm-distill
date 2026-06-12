"""LoRA supervised fine-tuning, plain transformers Trainer + peft.

Deliberately no higher-level SFT framework: the interesting parts, prompt
masking, the chat template, the adapter config, are a page of code, and owning
them keeps the repo auditable and stable against API churn.

Labels mask the prompt tokens (-100), so loss is computed only on the response:
the model learns to *write the summary*, not to reproduce the fact sheet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_features(
    tokenizer: Any, rows: list[dict[str, Any]], max_len: int = 1024
) -> list[dict[str, list[int]]]:
    """Tokenize chat-formatted (prompt, response) pairs with prompt masking."""
    features = []
    for row in rows:
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            add_generation_prompt=True,
            tokenize=False,
        )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(
            row["response"] + tokenizer.eos_token, add_special_tokens=False
        )["input_ids"]
        input_ids = (prompt_ids + response_ids)[:max_len]
        labels = ([-100] * len(prompt_ids) + response_ids)[:max_len]
        features.append({"input_ids": input_ids, "labels": labels})
    return features


class _Collator:
    """Right-pad input_ids with pad_token and labels with -100."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        width = max(len(item["input_ids"]) for item in batch)
        input_ids, labels, attention = [], [], []
        for item in batch:
            n = len(item["input_ids"])
            pad = width - n
            input_ids.append(item["input_ids"] + [self.pad_token_id] * pad)
            labels.append(item["labels"] + [-100] * pad)
            attention.append([1] * n + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attention),
        }


def train_lora(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    out_dir: Path,
    base_model: str = DEFAULT_BASE_MODEL,
    epochs: float = 3.0,
    lr: float = 1e-4,
    batch_size: int = 2,
    grad_accum: int = 8,
    lora_r: int = 16,
    max_steps: int = -1,
) -> dict[str, float]:
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model)
    model.config.use_cache = False

    lora = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.to(device)

    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=5,
        eval_strategy="epoch" if val_rows else "no",
        save_strategy="no",
        report_to=[],
        use_cpu=device == "cpu",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=build_features(tokenizer, train_rows),
        eval_dataset=build_features(tokenizer, val_rows) if val_rows else None,
        data_collator=_Collator(tokenizer.pad_token_id),
    )
    result = trainer.train()

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    metrics = {"train_loss": result.training_loss}
    if val_rows:
        metrics["eval_loss"] = trainer.evaluate().get("eval_loss", float("nan"))
    return metrics
