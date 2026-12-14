"""Specialist integration benchmark: merge Math/Code/JSON LoRA specialists.

Trains three tiny LoRA specialists (heterogeneous ranks 8/16/4) on one shared
base, then compares specialist-only, linear soup, TIES, DARE-TIES,
heterogeneous-rank SVD merge, and on-policy distillation across ALL tasks
simultaneously (multiple-choice completion scoring), exposing the see-saw
effect and its mitigation. Exports ``benchmarks/results/specialist_integration.csv``.
"""

from __future__ import annotations

import argparse
import copy
import csv
import random
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn

from posttrain_forge.data.templates import ByteTokenizer
from posttrain_forge.distill.opd import distill_fixed_batch
from posttrain_forge.merging.lora_merge import (
    LoRAAdapter,
    dare_ties_merge,
    linear_soup,
    merge_heterogeneous,
    ties_merge,
)
from posttrain_forge.training.lora_qlora import LoRALinear, _replace_linears
from posttrain_forge.training.tiny_lm import TinyCausalLM, TinyLMConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "benchmarks" / "results" / "specialist_integration.csv"
CSV_COLUMNS = [
    "method",
    "math_accuracy_pct",
    "code_accuracy_pct",
    "json_accuracy_pct",
    "mean_accuracy_pct",
    "see_saw_gap_pct",
]
_TOKENIZER = ByteTokenizer()
_END = 259


def _base_model(seed: int = 0) -> TinyCausalLM:
    torch.manual_seed(seed)
    return TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=512))


def _train_pairs(task: str) -> list[tuple[str, str]]:
    if task == "math":
        pairs = [(3, 4), (5, 6), (7, 8), (9, 2), (6, 6), (12, 3), (4, 9), (15, 5)]
        return [(f"{a}+{b}=", str(a + b)) for a, b in pairs]
    if task == "code":
        return [("add:", "a+b"), ("sub:", "a-b"), ("mul:", "a*b"), ("div:", "a/b")]
    pairs = [(1, "x"), (2, "y"), (3, "z")]
    return [(f"json {n}:", '{"answer": ' + str(n) + "}") for n, _ in pairs]


def _eval_items(task: str) -> list[tuple[str, str, list[str]]]:
    """(prompt, correct, distractors) retention items on specialist prompts."""
    if task == "math":
        items = []
        for prompt, gold in _train_pairs("math")[:4]:
            value = int(gold)
            items.append((prompt, gold, [str(value + 1), str(value - 2), str(value * 2)]))
        return items
    if task == "code":
        return [
            ("add:", "a+b", ["a-b", "a*b", "a/b"]),
            ("sub:", "a-b", ["a+b", "a*b", "a/b"]),
            ("mul:", "a*b", ["a+b", "a-b", "a/b"]),
            ("div:", "a/b", ["a+b", "a-b", "a*b"]),
        ]
    return [
        ("json 1:", '{"answer": 1}', ['{"answer": 2}', '{"ans": 1}', '{"answer": "1"}']),
        ("json 2:", '{"answer": 2}', ['{"answer": 1}', '{"ans": 2}', '{"answer": "2"}']),
        ("json 3:", '{"answer": 3}', ['{"answer": 4}', '{"ans": 3}', '{"answer": "3"}']),
    ]


def _batch(pairs: Sequence[tuple[str, str]]) -> tuple[torch.Tensor, torch.Tensor]:
    seqs: list[list[int]] = []
    labels: list[list[int]] = []
    for prompt, completion in pairs:
        p_ids = _TOKENIZER.encode(prompt)
        c_ids = _TOKENIZER.encode(completion) + [_END]
        seqs.append(p_ids + c_ids)
        labels.append([-100] * len(p_ids) + c_ids)
    max_len = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_len), 260, dtype=torch.long)
    lab = torch.full((len(seqs), max_len), -100, dtype=torch.long)
    for i, (seq, label_seq) in enumerate(zip(seqs, labels, strict=True)):
        ids[i, : len(seq)] = torch.tensor(seq)
        lab[i, : len(label_seq)] = torch.tensor(label_seq)
    return ids, lab


def _generic_pretrain_pairs(seed: int = 5) -> list[tuple[str, str]]:
    """Syntax-only pretraining corpus (no task answers: teaches bytes/format)."""
    rng = random.Random(seed)
    words = [
        "alpha",
        "bravo",
        "charlie",
        "delta",
        "echo",
        "river",
        "mountain",
        "ocean",
        "forest",
        "desert",
        "meadow",
        "harbor",
        "valley",
        "canyon",
        "glacier",
        "prairie",
        "amber",
        "basalt",
        "cobalt",
        "dune",
        "ember",
        "flint",
        "garnet",
    ]
    pairs: list[tuple[str, str]] = []
    for i in range(60):
        kind = i % 3
        if kind == 0:
            pairs.append((f"Describe topic{i}:", " ".join(rng.sample(words, 8)) + "."))
        elif kind == 1:
            pairs.append((f"Example json {i}:", '{"value": ' + str(rng.randint(50, 99)) + "}"))
        else:
            a, b = rng.randint(50, 99), rng.randint(50, 99)
            pairs.append((f"Expr {i}:", f"{a} + {b} = {a + b}"))
    return pairs


def pretrained_base(seed: int = 0) -> TinyCausalLM:
    """Base model pretrained on the generic corpus (embeddings/syntax only)."""
    model = _base_model(seed)
    ids, labels = _batch(_generic_pretrain_pairs(seed + 5))
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=8e-3, weight_decay=0.0)
    model.train()
    for _ in range(100):
        optimizer.zero_grad(set_to_none=True)
        output = model(ids, labels=labels)
        assert output.loss is not None
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
    model.eval()
    return model


def train_specialist(base: TinyCausalLM, task: str, rank: int, *, steps: int = 200) -> TinyCausalLM:
    """LoRA-fine-tune a copy of the pretrained *base* on one task."""
    model = copy.deepcopy(base)
    _replace_linears(model, lambda lin: LoRALinear(lin, rank=rank, alpha=2.0 * rank))
    for name, param in model.named_parameters():
        param.requires_grad_(name.endswith("lora_A") or name.endswith("lora_B"))
    ids, labels = _batch(_train_pairs(task))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=8e-3, weight_decay=0.0)
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        output = model(ids, labels=labels)
        assert output.loss is not None
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
    model.eval()
    return model


def _extract_adapters(model: TinyCausalLM) -> dict[str, LoRAAdapter]:
    adapters: dict[str, LoRAAdapter] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            adapters[name] = LoRAAdapter(
                a=module.lora_A.data.clone(),
                b=module.lora_B.data.clone(),
                alpha=float(module.alpha),
            )
    return adapters


def _apply_deltas(base: TinyCausalLM, deltas: dict[str, torch.Tensor]) -> TinyCausalLM:
    """Return a copy of *base* with merged deltas added to matching linears."""
    model = copy.deepcopy(base)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name in deltas and name != "lm_head":
            with torch.no_grad():
                module.weight.add_(deltas[name].to(module.weight.dtype))
    return model


def _completion_score(model: nn.Module, prompt: str, completion: str) -> float:
    p_ids = _TOKENIZER.encode(prompt)
    c_ids = _TOKENIZER.encode(completion) + [_END]
    seq = torch.tensor([p_ids + c_ids], dtype=torch.long)
    with torch.no_grad():
        output = model(seq)
    logits = output.logits if hasattr(output, "logits") else output[0]
    logps = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    targets = seq[:, 1:]
    token_logps = logps.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return float(token_logps[0, len(p_ids) - 1 :].sum().item())


def evaluate_task(model: nn.Module, task: str) -> float:
    """Multiple-choice accuracy (%) on *task*'s eval items."""
    correct = 0
    items = _eval_items(task)
    for prompt, gold, distractors in items:
        scores = [_completion_score(model, prompt, cand) for cand in [gold, *distractors]]
        if max(range(len(scores)), key=lambda i: scores[i]) == 0:
            correct += 1
    return 100.0 * correct / len(items)


def _row(method: str, model: nn.Module) -> dict[str, object]:
    accs = {task: evaluate_task(model, task) for task in ("math", "code", "json")}
    values = list(accs.values())
    return {
        "method": method,
        "math_accuracy_pct": round(accs["math"], 4),
        "code_accuracy_pct": round(accs["code"], 4),
        "json_accuracy_pct": round(accs["json"], 4),
        "mean_accuracy_pct": round(sum(values) / len(values), 4),
        "see_saw_gap_pct": round(max(values) - min(values), 4),
    }


def build_integration_rows(seed: int = 0) -> list[dict[str, object]]:
    """Train specialists, merge four ways (+OPD), evaluate all tasks."""
    base = pretrained_base(seed)
    ranks = {"math": 8, "code": 16, "json": 4}
    specialists = {
        task: train_specialist(base, task, ranks[task], steps=200)
        for task in ("math", "code", "json")
    }
    adapters = {task: _extract_adapters(model) for task, model in specialists.items()}
    layer_names = list(adapters["math"].keys())

    def merged_deltas(method: str) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for name in layer_names:
            deltas = [adapters[task][name].delta() for task in ("math", "code", "json")]
            if method == "linear_soup":
                out[name] = linear_soup(deltas)
            elif method == "ties":
                out[name] = ties_merge(deltas, trim_rate=0.8)
            elif method == "dare_ties":
                out[name] = dare_ties_merge(deltas, drop_rate=0.5, trim_rate=0.8, seed=seed)
            elif method == "heterogeneous_svd":
                merged = merge_heterogeneous(
                    [adapters[task][name] for task in ("math", "code", "json")],
                    target_rank=6,
                    method="linear",
                )
                out[name] = merged.reconstructed_delta
            else:  # pragma: no cover - guarded by caller
                raise ValueError(method)
        return out

    rows: list[dict[str, object]] = []
    for task, model in specialists.items():
        rows.append(_row(f"specialist_{task}_only", model))
    merged_models: dict[str, TinyCausalLM] = {}
    for method, label in (
        ("linear_soup", "linear_soup"),
        ("ties", "ties"),
        ("dare_ties", "dare_ties"),
        ("heterogeneous_svd", "heterogeneous_rank_svd_merge"),
    ):
        merged_models[method] = _apply_deltas(base, merged_deltas(method))
        rows.append(_row(label, merged_models[method]))

    # On-policy distillation: soup student learns from each specialist teacher.
    student = copy.deepcopy(merged_models["linear_soup"])
    for task in ("math", "code", "json"):
        ids, _labels = _batch(_train_pairs(task))
        prompt_lens = [len(_TOKENIZER.encode(p)) for p, _ in _train_pairs(task)]
        mask = torch.zeros_like(ids)
        for i, plen in enumerate(prompt_lens):
            mask[i, plen:] = 1
        distill_fixed_batch(
            student, specialists[task], ids, mask, steps=12, lr=3e-3, estimator="reinforce"
        )
    rows.append(_row("on_policy_distillation", student))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_CSV))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rows = build_integration_rows(seed=args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"{row['method']}: math={row['math_accuracy_pct']}% "
            f"code={row['code_accuracy_pct']}% json={row['json_accuracy_pct']}% "
            f"mean={row['mean_accuracy_pct']}% gap={row['see_saw_gap_pct']}%"
        )
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
