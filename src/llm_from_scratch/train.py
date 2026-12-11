"""Training loop adapted from chapter 5 of Sebastian Raschka's LLMs-from-scratch."""

import argparse
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import tiktoken
import torch
from torch.nn.functional import cross_entropy

from .data import create_dataloader_v1
from .generate import generate, resolve_device, text_to_token_ids, token_ids_to_text
from .model import GPT_CONFIG_124M, GPT_CONFIG_SMALL, GPTModel


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    return cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def calc_loss_loader(data_loader, model, device, num_batches=None):
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    if num_batches == 0:
        return float("nan")

    total_loss = 0.0
    for input_batch, target_batch in islice(data_loader, num_batches):
        total_loss += calc_loss_batch(input_batch, target_batch, model, device).item()
    return total_loss / num_batches


@torch.no_grad()
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    was_training = model.training
    model.eval()
    train_loss = calc_loss_loader(train_loader, model, device, eval_iter)
    val_loss = calc_loss_loader(val_loader, model, device, eval_iter)
    model.train(was_training)
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context, sample_tokens):
    was_training = model.training
    model.eval()
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    token_ids = generate(model, encoded, sample_tokens, model.pos_emb.num_embeddings)
    print(token_ids_to_text(token_ids, tokenizer).replace("\n", " "), flush=True)
    model.train(was_training)


def train_model_simple(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs,
    eval_freq,
    eval_iter,
    start_context,
    tokenizer,
    sample_tokens=50,
):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(
                    f"Ep {epoch + 1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}",
                    flush=True,
                )

        if sample_tokens:
            generate_and_print_sample(model, tokenizer, device, start_context, sample_tokens)

    return train_losses, val_losses, track_tokens_seen


def make_loaders(text, context_length, batch_size):
    split_idx = int(0.90 * len(text))
    train_loader = create_dataloader_v1(
        text[:split_idx],
        batch_size=batch_size,
        max_length=context_length,
        stride=context_length,
    )
    val_loader = create_dataloader_v1(
        text[split_idx:],
        batch_size=batch_size,
        max_length=context_length,
        stride=context_length,
        drop_last=False,
        shuffle=False,
    )
    if len(train_loader) == 0:
        raise ValueError("The training split has no full batch. Use more text or a smaller batch.")
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description="Train a GPT model from random weights.")
    parser.add_argument("--data", type=Path, default=Path("the-verdict.txt"))
    parser.add_argument("--model", choices=("small", "124m"), default="small")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-batches", type=int, default=5)
    parser.add_argument("--sample-tokens", type=int, default=50)
    parser.add_argument("--prompt", default="Every effort moves you")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/model.pth"))
    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.eval_every, args.eval_batches) < 1:
        parser.error("Epochs, batch size, and evaluation settings must be positive.")
    if args.sample_tokens < 0 or (args.sample_tokens and not args.prompt):
        parser.error("Use a nonnegative sample length and a nonempty prompt for sampling.")

    config = GPT_CONFIG_SMALL if args.model == "small" else GPT_CONFIG_124M
    try:
        device = resolve_device(args.device)
        text = args.data.read_text(encoding="utf-8")
        train_loader, val_loader = make_loaders(text, config["context_length"], args.batch_size)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    torch.manual_seed(123)
    model = GPTModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
    tokenizer = tiktoken.get_encoding("gpt2")

    print(
        f"Training {args.model} on {device} "
        f"({len(train_loader)} train batches, {len(val_loader)} validation batches)",
        flush=True,
    )
    train_losses, val_losses, tokens_seen = train_model_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        args.epochs,
        args.eval_every,
        args.eval_batches,
        args.prompt,
        tokenizer,
        sample_tokens=args.sample_tokens,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "config": config,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "tokens_seen": tokens_seen,
    }
    with TemporaryDirectory(dir=args.output.parent) as directory:
        pending = Path(directory) / args.output.name
        torch.save(checkpoint, pending)
        pending.replace(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
