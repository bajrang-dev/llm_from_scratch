"""Sampling adapted from chapter 5 of Sebastian Raschka's LLMs-from-scratch."""

import argparse
import math
from pathlib import Path
from zipfile import is_zipfile

import tiktoken
import torch

from .model import GPT_CONFIG_124M, GPTModel


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded, dtype=torch.long).unsqueeze(0)


def token_ids_to_text(token_ids, tokenizer):
    return tokenizer.decode(token_ids.squeeze(0).tolist())


@torch.no_grad()
def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    if eos_id is not None and idx.shape[0] != 1:
        raise ValueError("EOS stopping expects one prompt.")

    for _ in range(max_new_tokens):
        logits = model(idx[:, -context_size:])[:, -1, :]

        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            logits = logits.masked_fill(logits < top_logits[:, -1:], -torch.inf)

        if temperature > 0:
            logits = logits / temperature
            logits = logits - logits.max(dim=-1, keepdim=True).values
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        if eos_id is not None and idx_next.item() == eos_id:
            break

        idx = torch.cat((idx, idx_next), dim=1)

    return idx


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Install the CUDA extra and check your driver.")
    return torch.device(name)


def load_trained_model(path):
    checkpoint = torch.load(
        path, map_location="cpu", weights_only=True, mmap=is_zipfile(path)
    )
    config = checkpoint.get("config", GPT_CONFIG_124M)
    with torch.device("meta"):
        model = GPTModel(config)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), assign=True)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Generate text with a trained GPT model.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--pretrained", choices=("124M", "355M", "774M", "1558M"))
    parser.add_argument("--models-dir", type=Path, default=Path("gpt2"))
    parser.add_argument("--download", action="store_true", help="Fetch the GPT-2 checkpoint.")
    parser.add_argument("--prompt", default="Every effort moves you")
    parser.add_argument("--tokens", type=int, default=25)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    if not args.prompt:
        parser.error("--prompt must contain at least one token")
    if args.tokens < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--tokens and --temperature must be nonnegative and finite")
    if args.top_k is not None and not 1 <= args.top_k <= GPT_CONFIG_124M["vocab_size"]:
        parser.error("--top-k must be between 1 and 50257")
    if args.download and args.pretrained is None:
        parser.error("--download requires --pretrained")

    try:
        device = resolve_device(args.device)
        if args.checkpoint is not None:
            model = load_trained_model(args.checkpoint)
        else:
            from .pretrained import load_pretrained_gpt2

            model = load_pretrained_gpt2(args.pretrained, args.models_dir, download=args.download)
    except FileNotFoundError as error:
        parser.error(str(error))
    except ModuleNotFoundError as error:
        if error.name not in {"numpy", "tensorflow", "requests", "tqdm"}:
            raise
        parser.error("Add --extra pretrained to install the GPT-2 checkpoint dependencies.")
    except ValueError as error:
        parser.error(str(error))

    model.to(device)
    tokenizer = tiktoken.get_encoding("gpt2")
    tokens = generate(
        model,
        text_to_token_ids(args.prompt, tokenizer).to(device),
        max_new_tokens=args.tokens,
        context_size=model.pos_emb.num_embeddings,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_id=tokenizer.eot_token,
    )
    print(token_ids_to_text(tokens, tokenizer))


if __name__ == "__main__":
    main()
