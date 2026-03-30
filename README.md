# OLMo2 Inference from Scratch in PyTorch

This project implements a lightweight **PyTorch inference pipeline** for **OLMo-2-0425-1B-Instruct**, with a focus on understanding transformer internals and memory-efficient execution.

The code manually reconstructs several core components of LLM inference, including:

- token embedding lookup
- RMS normalization
- rotary positional embeddings (RoPE)
- self-attention with KV cache
- SwiGLU-style MLP
- greedy decoding
- runtime benchmarking
- a custom bump allocator for temporary tensor reuse

This repository is mainly intended for **educational use and experimentation**, not production deployment.

## Features

- Loads pretrained weights from Hugging Face
- Uses `safetensors` for efficient checkpoint loading
- Precomputes RoPE matrices
- Implements a custom **BumpAllocator** for temporary memory reuse
- Supports **KV caching** for autoregressive decoding
- Includes a simple **greedy generation** loop
- Benchmarks runtime across multiple input lengths

## Model

The implementation uses the following pretrained model:

- **Model**: `allenai/OLMo-2-0425-1B-Instruct`

The tokenizer, model config, and weights are loaded directly from Hugging Face.

## Main Components

### `load_olmo2(device='cpu')`

This function:

- downloads model weights from Hugging Face
- loads the tokenizer and config
- precomputes rotary embedding coefficients
- returns:
  - `state_dict`
  - `tokenizer`
  - `config`
  - `rope_precomputed`

### `BumpAllocator`

A simple custom allocator that preallocates a block of memory and reuses it for temporary tensors during inference.

Its purpose is to:

- reduce repeated dynamic allocations
- make temporary memory usage more predictable
- illustrate manual memory management ideas in PyTorch

`BumpAllocatorScope` is used as a context manager so temporary allocations can be discarded automatically when exiting a block.

### `Olmo2Model`

This class implements the full forward pass of the transformer.

Key internal buffers include:

- `k_cache`: cached keys for each layer
- `v_cache`: cached values for each layer
- `embeddings`: working hidden states
- `positions`: token positions
- `rope_matrix`: RoPE matrices for current tokens
- `attn_mask`: causal attention mask
- `logits`: logits for the last token

## Forward Pass

The forward pass takes:

- `token_ids`: a 1D tensor of token IDs
- `positions`: a 1D tensor of position IDs

It performs the following steps:

1. token embedding lookup
2. RoPE matrix selection
3. causal mask construction
4. layer-by-layer transformer inference
   - self-attention
   - MLP
5. final normalization
6. output projection to logits for the last token

## Attention

The self-attention implementation includes:

- Q / K / V projections
- query/key normalization
- RoPE application
- KV cache update
- masked attention score computation
- numerically safer FP32 softmax
- output projection
- residual connection

Attention is computed explicitly and head by head, which keeps the logic transparent and easy to follow.

## MLP

The MLP block uses:

- `up_proj`
- `gate_proj`
- `down_proj`

The activation function is **SiLU**, and the structure matches the gated feedforward style commonly used in modern transformer models.

The block also includes:

- post-feedforward normalization
- residual connection

## Generation

The `generate(...)` function performs simple **greedy decoding**.

It:

- tokenizes the prompt
- processes the prompt in chunks of `max_inputlen`
- repeatedly selects the next token using `argmax`
- stops when EOS is generated or the maximum number of generated tokens is reached

Generated text is printed directly to standard output.

## Benchmarking

The script benchmarks average forward-pass runtime for the following input sizes:

```python
input_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]
```

For each input size, it:

1. creates a model with that `max_inputlen`
2. runs a warm-up pass
3. measures the average runtime over multiple runs
4. prints the results in a table

This makes it easy to observe how inference cost scales with sequence length.

## Requirements

Install dependencies with:

```bash
pip install torch transformers huggingface_hub safetensors
```

To run on GPU, make sure:

- PyTorch is installed with CUDA support
- your machine has a compatible NVIDIA GPU

## Usage

Run the script with:

```bash
python Code.py
```

The script will:

1. load the OLMo2 model
2. run a simple generation test
3. benchmark runtime for multiple input lengths

## Example Prompt

The included prompt is:

```text
<|endoftext|><|user|>
What is 13+5?
<|assistant|>
```

## Device Configuration

The current code uses:

```python
device = 'cuda'
```

If CUDA is not available on your machine, change it to:

```python
device = 'cpu'
```

## Limitations

This implementation is designed for learning and experimentation, so it has several limitations:

- inference only, no training support
- greedy decoding only
- no top-k / top-p sampling
- no batching support
- fixed cache length design
- bump allocator memory may need manual adjustment
- prioritizes clarity over peak performance

## Educational Purpose

This project is useful for understanding:

- transformer inference internals
- KV cache mechanics
- practical RoPE application
- RMSNorm implementation
- manual memory reuse strategies in PyTorch

It is a good reference for anyone who wants to study LLM inference beyond high-level framework APIs.

## Possible Improvements

Potential extensions include:

- top-k / top-p sampling
- batched inference
- more optimized attention kernels
- improved mixed precision support
- better memory profiling
- longer-context support
- modular refactoring
- unit tests for core components

## Disclaimer

This is a simplified manual implementation of transformer inference using pretrained OLMo2 weights. It is not an official AllenAI implementation and is not optimized for production use.

## License

Before redistribution or commercial use, check the license terms of:

- this project
- `allenai/OLMo-2-0425-1B-Instruct`
- all third-party dependencies
