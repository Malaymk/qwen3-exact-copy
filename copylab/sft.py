"""Portable single-GPU LoRA-SFT and greedy evaluation for the exact-copy study."""
import argparse
import hashlib
import json
from pathlib import Path

from .data import LEGACY_SYSTEM, ROOT, selection, split
from .replay import exact
from .synthetic import SYSTEM

SEED = 719
STOP = [151645, 151643]
PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(tok, row, system=SYSTEM):
    dialog = [{"role": "system", "content": system}, {"role": "user", "content": row["prompt"]}]
    prefix = tok.apply_chat_template(dialog, tokenize=True, add_generation_prompt=True,
                                     enable_thinking=False)
    gold = tok.encode(row["target"], add_special_tokens=False)
    if tok.decode(gold, clean_up_tokenization_spaces=False) != row["target"]:
        raise ValueError("Non-reversible target " + row["id"])
    answer = gold + [tok.eos_token_id]
    if len(prefix) + len(answer) > 768:
        raise ValueError("Refuse to truncate " + row["id"])
    return prefix + answer, [-100] * len(prefix) + answer


def pad_items(items, pad):
    width = max(len(x) for x, _ in items)
    result = {"input_ids": [], "labels": [], "attention_mask": []}
    for x, y in items:
        n = width - len(x)
        result["input_ids"].append(x + [pad] * n)
        result["labels"].append(y + [-100] * n)
        result["attention_mask"].append([1] * len(x) + [0] * n)
    return result


def tokenizer(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    tok.backend_tokenizer.normalizer = None
    expected = json.loads((ROOT / "evidence/run.json").read_text())["tokenizer_sha256"]
    actual = hashlib.sha256(tok.backend_tokenizer.to_str(pretty=True).encode()).hexdigest()
    if actual != expected or [tok.eos_token_id, tok.pad_token_id] != STOP:
        raise ValueError("Check Qwen revision and pinned tokenizer version")
    tok.padding_side = "left"
    return tok


def load_model(path, adapter=None, train=False):
    import torch
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, PeftModel, get_peft_model
    m = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": 0})
    if adapter:
        m = PeftModel.from_pretrained(m, str(adapter), is_trainable=train)
    elif train:
        m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                           bias="none", task_type="CAUSAL_LM", target_modules=PROJECTIONS))
    if train and sum(p.numel() for p in m.parameters() if p.requires_grad) != 43646976:
        raise ValueError("Unexpected number of LoRA parameters")
    m.config.use_cache = not train
    return m.train(train)


def write(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=True), file=f)


def train(args, tok):
    import torch
    from transformers import set_seed
    legacy = args.stage == "legacy"
    if legacy and args.adapter:
        raise ValueError("Legacy training starts from the base model")
    rows = split("legacy_train" if legacy else "train")
    data = [encode(tok, r, LEGACY_SYSTEM if legacy else SYSTEM) for r in rows]
    set_seed(SEED)
    model = load_model(args.model, args.adapter, train=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    set_seed(SEED)
    for epoch in (1, 2):
        rng = torch.Generator().manual_seed(SEED + epoch - 1)
        order = torch.randperm(len(data), generator=rng).tolist()
        trace = []
        for start in range(0, len(data), 8):
            opt.zero_grad(set_to_none=True)
            losses = []
            for j in range(start, start + 8, 2):
                batch = pad_items([data[i] for i in order[j:j+2]], tok.pad_token_id)
                inputs = {k: torch.tensor(v, device="cuda") for k,v in batch.items()}
                loss = model(**inputs).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                (loss / 4).backward()
                losses.append(loss.detach())
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            trace.append(dict(epoch=epoch, step=len(trace)+1,
                              loss=float(torch.stack(losses).mean()), norm=float(norm)))
        target = args.out / f"epoch-{epoch}"
        model.save_pretrained(target, safe_serialization=True, save_embedding_layers=False)
        write(target / "steps.jsonl", trace)
        print(target, len(trace), "updates", flush=True)
    del opt, model, params, loss
    torch.cuda.empty_cache()
    counts = {}
    if not legacy:
        for i in (1, 2):
            net = load_model(args.model, args.out / f"epoch-{i}")
            counts[i] = evaluate(net, tok, selection(), args.out / f"val-{i}.jsonl")
            del net
            torch.cuda.empty_cache()
    best = max(counts, key=counts.get) if counts else 2
    print("selected epoch:", best)
    (args.out / "selection.json").write_text(json.dumps(dict(epoch=best, counts=counts)))


def evaluate(net, tok, rows, output):
    import torch
    from transformers import GenerationConfig
    cfg = GenerationConfig(max_new_tokens=256, do_sample=False, num_beams=1, use_cache=True,
                           bos_token_id=151643, eos_token_id=STOP, pad_token_id=tok.pad_token_id)
    predictions = []
    for i in range(0, len(rows), 16):
        batch = rows[i:i+16]
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in batch]
        inputs = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
        width = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            seq = net.generate(**inputs, generation_config=cfg, use_model_defaults=False)
        for r, ids in zip(batch, seq[:, width:].tolist(), strict=True):
            end = next((j for j,x in enumerate(ids) if x in STOP), len(ids))
            text = tok.decode(ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            predictions.append(dict(id=r["id"], prediction=text, correct=exact(text, r["target"])))
    write(output, predictions)
    n = sum(p["correct"] for p in predictions)
    print(output, f"{n}/{len(rows)}")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["legacy", "challenge", "evaluate"])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import torch
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        parser.error("Expose one BF16-capable CUDA GPU")
    tok = tokenizer(args.model)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.stage == "evaluate":
        net = load_model(args.model, args.adapter)
        for name in ("blind", "legacy_test"):
            evaluate(net, tok, split(name), args.out / (name + ".jsonl"))
    else:
        train(args, tok)


if __name__ == "__main__":
    main()
