# BPE Tokenizer (C++17 & Python)

A hobby / educational byte-level **Byte Pair Encoding (BPE)** tokenizer implemented from scratch in C++17 with Python bindings via `nanobind`. Built out of curiosity to explore how subword tokenizers work under the hood.

## Features

- Byte-level BPE training (in-memory and streaming `train_from_file` with `min_frequency`)
- Lossless UTF-8 encode / decode round-trip
- Special token support using a custom `Trie`
- Multithreaded encoding in C++ and `encode_batch` / zero-copy NumPy (`encode_np`) in Python
- Binary model save / load with basic integrity checks
- Unit tests in C++ (`ctest`) and Python (`pytest`)

## Build & Test

### C++

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

### Python

```bash
pip install --no-build-isolation nanobind scikit-build-core numpy pytest
pip install --no-build-isolation .
pytest tests/test_python.py -v
```

## Example

```python
from bpe_tokenizer import BPETokenizer

tok = BPETokenizer()
tok.train("Byte pair encoding in C++17.", target_vocab_size=300)
tok.add_special_token("<|endoftext|>")

ids = tok.encode("Byte pair encoding.<|endoftext|>")
print(tok.decode(ids))
```

## License

MIT — see [LICENSE](LICENSE).
