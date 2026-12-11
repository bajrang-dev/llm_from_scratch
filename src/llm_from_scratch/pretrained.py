# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
# https://www.manning.com/books/build-a-large-language-model-from-scratch
# https://github.com/rasbt/LLMs-from-scratch
# Adapted to support local checkpoints and load weights into this project's GPT model.

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .model import GPTModel


MODEL_SIZES = ("124M", "355M", "774M", "1558M")
SOURCES = {
    "openai": "https://openaipublic.blob.core.windows.net/gpt-2/models",
    "hf": "https://huggingface.co/rasbt/gpt2-tensorflow/resolve/main",
    "backblaze": "https://f001.backblazeb2.com/file/LLMs-from-scratch/gpt2",
}
CHECKPOINT_FILES = (
    "checkpoint",
    "encoder.json",
    "hparams.json",
    "model.ckpt.data-00000-of-00001",
    "model.ckpt.index",
    "model.ckpt.meta",
    "vocab.bpe",
)


def download_file(url, destination, backup_url=None, second_backup_url=None):
    import requests
    from tqdm import tqdm

    urls = [url for url in (url, backup_url, second_backup_url) if url is not None]
    destination = Path(destination)
    file_size = None
    for index, download_url in enumerate(urls):
        try:
            with requests.get(
                download_url,
                stream=True,
                timeout=60,
                headers={"Accept-Encoding": "identity"},
            ) as response:
                response.raise_for_status()
                file_size = int(response.headers.get("Content-Length", 0))
                if file_size and destination.is_file() and destination.stat().st_size == file_size:
                    print(f"File already exists and is up-to-date: {destination}")
                    return

                with TemporaryDirectory(dir=destination.parent) as temporary_dir:
                    temporary_path = Path(temporary_dir) / "download"
                    with temporary_path.open("wb") as file, tqdm(
                        total=file_size, unit="iB", unit_scale=True, desc=destination.name
                    ) as progress:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            file.write(chunk)
                            progress.update(len(chunk))
                        if file_size and file.tell() != file_size:
                            raise requests.exceptions.ChunkedEncodingError(
                                f"Incomplete download from {download_url}"
                            )
                    temporary_path.replace(destination)
                return
        except requests.exceptions.RequestException:
            if index + 1 == len(urls):
                if file_size is None and destination.is_file():
                    print(f"Could not verify the download online. Using local file: {destination}")
                    return
                raise
            print(f"Download from {download_url} failed. Trying {urls[index + 1]}.")


def load_gpt2_params_from_tf_ckpt(checkpoint, settings):
    import numpy as np
    import tensorflow as tf

    reader = tf.train.load_checkpoint(str(checkpoint))
    params = {"blocks": [{} for _ in range(settings["n_layer"])]}
    for name in reader.get_variable_to_shape_map():
        value = np.squeeze(reader.get_tensor(name))
        parts = name.split("/")[1:]
        target = params
        if parts[0].startswith("h"):
            target = params["blocks"][int(parts[0][1:])]
        _set_nested_weight(target, parts[1:] or parts, value)
    return params


def _set_nested_weight(target, keys, value):
    for key in keys[:-1]:
        target = target.setdefault(key, {})
    target[keys[-1]] = value


def _download_checkpoint(model_size, models_dir, source):
    if model_size not in MODEL_SIZES:
        raise ValueError(f"Unknown model size {model_size!r}. Choose from {MODEL_SIZES}.")
    if source is not None and source not in SOURCES:
        raise ValueError(f"Unknown source {source!r}. Choose from {tuple(SOURCES)}.")

    model_dir = Path(models_dir) / model_size
    model_dir.mkdir(parents=True, exist_ok=True)
    base_urls = SOURCES.values() if source is None else [SOURCES[source]]
    for filename in CHECKPOINT_FILES:
        urls = [f"{base_url}/{model_size}/{filename}" for base_url in base_urls]
        download_file(urls[0], model_dir / filename, *urls[1:])
    return model_dir


def download_and_load_gpt2(model_size, models_dir, source=None):
    """Download the checkpoint from the first available mirror and read its weights."""
    model_dir = _download_checkpoint(model_size, models_dir, source)
    settings = _read_checkpoint_settings(model_dir)
    return settings, load_gpt2_params_from_tf_ckpt(_checkpoint_path(model_dir), settings)


def _read_checkpoint_settings(model_dir):
    settings_path = model_dir / "hparams.json"
    if not settings_path.is_file():
        raise FileNotFoundError(f"Missing {settings_path}. Pass download=True to fetch it.")
    with settings_path.open(encoding="utf-8") as file:
        return json.load(file)


def _checkpoint_path(model_dir):
    import tensorflow as tf

    checkpoint = tf.train.latest_checkpoint(str(model_dir))
    if checkpoint is None:
        raise FileNotFoundError(f"No TensorFlow checkpoint in {model_dir}. Pass download=True to fetch it.")
    return checkpoint


def _copy_parameter(parameter, values):
    if parameter.shape != values.shape:
        raise ValueError(f"Shape mismatch: expected {parameter.shape}, got {values.shape}")
    parameter.copy_(torch.as_tensor(values))


def _copy_block_weights(block, weights):
    import numpy as np

    attention = weights["attn"]
    q_w, k_w, v_w = np.split(attention["c_attn"]["w"], 3, axis=-1)
    q_b, k_b, v_b = np.split(attention["c_attn"]["b"], 3, axis=-1)
    _copy_parameter(block.att.W_query.weight, q_w.T)
    _copy_parameter(block.att.W_key.weight, k_w.T)
    _copy_parameter(block.att.W_value.weight, v_w.T)
    _copy_parameter(block.att.W_query.bias, q_b)
    _copy_parameter(block.att.W_key.bias, k_b)
    _copy_parameter(block.att.W_value.bias, v_b)
    _copy_parameter(block.att.out_proj.weight, attention["c_proj"]["w"].T)
    _copy_parameter(block.att.out_proj.bias, attention["c_proj"]["b"])

    mlp = weights["mlp"]
    _copy_parameter(block.ff.layers[0].weight, mlp["c_fc"]["w"].T)
    _copy_parameter(block.ff.layers[0].bias, mlp["c_fc"]["b"])
    _copy_parameter(block.ff.layers[2].weight, mlp["c_proj"]["w"].T)
    _copy_parameter(block.ff.layers[2].bias, mlp["c_proj"]["b"])

    _copy_parameter(block.norm1.scale, weights["ln_1"]["g"])
    _copy_parameter(block.norm1.shift, weights["ln_1"]["b"])
    _copy_parameter(block.norm2.scale, weights["ln_2"]["g"])
    _copy_parameter(block.norm2.shift, weights["ln_2"]["b"])


@torch.no_grad()
def load_weights_into_gpt(gpt, params):
    if len(gpt.trf_blocks) != len(params["blocks"]):
        raise ValueError("The checkpoint and model have different numbers of transformer blocks.")

    _copy_parameter(gpt.pos_emb.weight, params["wpe"])
    _copy_parameter(gpt.tok_emb.weight, params["wte"])
    _copy_parameter(gpt.final_norm.scale, params["g"])
    _copy_parameter(gpt.final_norm.shift, params["b"])
    _copy_parameter(gpt.out_head.weight, params["wte"])
    for block, weights in zip(gpt.trf_blocks, params["blocks"], strict=True):
        _copy_block_weights(block, weights)


@torch.no_grad()
def _copy_checkpoint_weights(model, reader):
    import numpy as np

    token_embeddings = reader.get_tensor("model/wte")
    _copy_parameter(model.tok_emb.weight, token_embeddings)
    _copy_parameter(model.out_head.weight, token_embeddings)
    del token_embeddings
    _copy_parameter(model.pos_emb.weight, reader.get_tensor("model/wpe"))
    _copy_parameter(model.final_norm.scale, reader.get_tensor("model/ln_f/g"))
    _copy_parameter(model.final_norm.shift, reader.get_tensor("model/ln_f/b"))

    names = reader.get_variable_to_shape_map()
    for index, block in enumerate(model.trf_blocks):
        prefix = f"model/h{index}/"
        weights = {}
        for name in names:
            if name.startswith(prefix):
                keys = name.removeprefix(prefix).split("/")
                _set_nested_weight(weights, keys, np.squeeze(reader.get_tensor(name)))
        _copy_block_weights(block, weights)


def load_pretrained_gpt2(model_size="124M", models_dir="gpt2", *, download=False, source=None):
    """Load GPT-2 weights into a CPU model in evaluation mode."""
    if model_size not in MODEL_SIZES:
        raise ValueError(f"Unknown model size {model_size!r}. Choose from {MODEL_SIZES}.")
    if download:
        model_dir = _download_checkpoint(model_size, models_dir, source)
    else:
        model_dir = Path(models_dir) / model_size
    settings = _read_checkpoint_settings(model_dir)

    config = {
        "vocab_size": settings["n_vocab"],
        "context_length": settings["n_ctx"],
        "emb_dim": settings["n_embd"],
        "n_heads": settings["n_head"],
        "n_layers": settings["n_layer"],
        "drop_rate": 0.1,
        "qkv_bias": True,
    }
    model = GPTModel(config)

    import tensorflow as tf

    reader = tf.train.load_checkpoint(_checkpoint_path(model_dir))
    _copy_checkpoint_weights(model, reader)
    return model.eval()
