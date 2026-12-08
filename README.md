# Transformer inference in C++

A small CPU language model that completes short weather reports. The C++17 executable loads a trained character-level transformer, converts its weights to the selected precision, and generates text one character at a time. The checkpoint ships with the repository.

## Run it

From the repository root, use a C++17 compiler and CMake.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
./build/weather --prompt "the sky " --tokens 24
./build/weather --precision int8 --threads 2 --prompt "the " --prompt "rain "
```

With a Visual Studio generator on Windows, use `build\Release\weather.exe`. A single-file build also works with `c++ -std=c++17 -O2 -pthread src/main.cpp -o weather`.

## How it works

The model uses character and learned positional embeddings, one causal self-attention head, a two-layer ReLU feed-forward block, residual connections and greedy decoding. Each prompt has its own key/value cache. Worker threads process independent prompts against shared immutable weights and return results in input order.

The loader supports FP32, IEEE binary16 and symmetric INT8 with one scale per matrix row. All modes accumulate in FP32. Quantization reduces the in-memory weight payload. The text checkpoint on disk is identical for all three modes.

| Weight format | In-memory weights, including INT8 scales |
| --- | ---: |
| FP32 | 27,264 bytes |
| FP16 | 13,632 bytes |
| INT8 | 7,856 bytes |

The context is 48 characters including the prompt and requested output. The training alphabet contains lowercase characters, a space and a period. The model learned from a small, synthetic corpus of weather observations and can produce incomplete or ungrammatical sentences.

## Verify and retrain

```sh
python verify.py ./build/weather
```

The verifier checks last-token logits against an independently computed NumPy reference, quantized weight storage, next-token selection, batch order, and input bounds. Use `--logits` to inspect a prompt's scores.

To regenerate the checkpoint, install NumPy and run `python train.py`. The trainer constructs the corpus from the phrases in its source, optimizes the parameters with Adam, and exports the weights and reference logits. It uses seed 42 and 750 steps by default.
