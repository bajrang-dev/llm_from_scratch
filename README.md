# LLM from scratch

I worked through Sebastian Raschka's *Build a Large Language Model (From Scratch)* and trained a GPT-style model in PyTorch on Edith Wharton's *The Verdict*.

The training loop starts from random weights. I split the text 90/10 before building token windows. Each target window is the input window shifted by one token. The model uses causal self-attention to predict the next token, and the loop updates the weights with cross-entropy and AdamW. It logs training and validation loss and generates a sample after each epoch.

## Run it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the repo root. The first run fetches the GPT-2 tokenizer files.

```sh
uv sync --locked --extra cpu
uv run --locked --extra cpu llm-train
uv run --locked --extra cpu llm-generate --checkpoint checkpoints/model.pth --prompt "Every effort moves you"
```

The default run trains a two-layer model for one epoch. It saves the model, optimizer state, and loss history in the checkpoint. Use `--data path/to/text.txt` to train on another UTF-8 text file.

The original `124m` preset uses 12 layers, 12 attention heads, and a 256-token context. The input embeddings and output head have separate weights, giving it about 162M trainable parameters. To run it for 10 epochs on an NVIDIA GPU with CUDA 12.6 support:

```sh
uv run --locked --extra cuda llm-train --model 124m --epochs 10 --device cuda
```

## What I saw

These losses are from my original notebook run with the `124m` preset on *The Verdict*.

| Step | Train loss | Validation loss |
| ---: | ---: | ---: |
| 0 | 9.825 | 9.931 |
| 45 | 3.843 | 6.124 |
| 85 | 0.773 | 6.372 |

Validation loss reached its lowest logged value at step 45 and rose again as training loss kept falling. The model started to overfit the short story.

## Code

- [data.py](src/llm_from_scratch/data.py) builds the input and target batches.
- [model.py](src/llm_from_scratch/model.py) defines attention, the transformer blocks, and the output head.
- [train.py](src/llm_from_scratch/train.py) handles training, evaluation, and checkpoint saves.
- [generate.py](src/llm_from_scratch/generate.py) loads a checkpoint and samples a continuation.

I also tried loading OpenAI's GPT-2 weights into the same model code. The optional `pretrained` extra installs the TensorFlow checkpoint reader.

```sh
uv run --locked --extra cpu --extra pretrained llm-generate --pretrained 124M --download
```

## Credits

The Python modules adapt the companion code from Sebastian Raschka's book. [Book](https://www.manning.com/books/build-a-large-language-model-from-scratch) · [Companion code](https://github.com/rasbt/LLMs-from-scratch) · [Apache 2.0 license](LICENSE.txt)

The training text is Edith Wharton's *The Verdict*, from *The Descent of Man and Other Stories*. [Project Gutenberg](https://www.gutenberg.org/ebooks/306)
