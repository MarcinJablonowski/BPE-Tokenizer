#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <thread>

#include "BPETokenizer.h"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_core, m) {
    m.doc() = "High-Performance O(N log V) C++17 BPE Tokenizer";

    nb::class_<BPETokenizer>(m, "BPETokenizer")
        .def(nb::init<>())
        .def("set_parallel", &BPETokenizer::set_parallel, "enable"_a)
        .def("is_parallel", &BPETokenizer::is_parallel)
        .def("add_special_token", &BPETokenizer::add_special_token, "token"_a)
        .def("train", [](BPETokenizer& tok, const std::string& text, int32_t target_vocab_size, int64_t min_frequency) {
            nb::gil_scoped_release release;
            tok.train(text, target_vocab_size, min_frequency);
        }, "text"_a, "target_vocab_size"_a, "min_frequency"_a = 1)
        .def("train_from_file", [](BPETokenizer& tok, const std::string& filepath, int32_t target_vocab_size, size_t chunk_bytes, int64_t min_frequency) {
            bool ok = false;
            {
                nb::gil_scoped_release release;
                ok = tok.train_from_file(filepath, target_vocab_size, chunk_bytes, min_frequency);
            }
            return ok;
        }, "filepath"_a, "target_vocab_size"_a, "chunk_bytes"_a = 64 * 1024 * 1024, "min_frequency"_a = 1)
        .def("encode", [](const BPETokenizer& tok, const std::string& text, bool allowed_special) {
            std::vector<int32_t> out;
            {
                nb::gil_scoped_release release;
                out = tok.encode(text, allowed_special);
            }
            return out;
        }, "text"_a, "allowed_special"_a = true)
        .def("encode_int64", [](const BPETokenizer& tok, const std::string& text, bool allowed_special) {
            std::vector<int64_t> out;
            {
                nb::gil_scoped_release release;
                out = tok.encode_int64(text, allowed_special);
            }
            return out;
        }, "text"_a, "allowed_special"_a = true)
        .def("encode_np", [](const BPETokenizer& tok, const std::string& text, bool allowed_special) {
            std::vector<int32_t>* vec = new std::vector<int32_t>();
            {
                nb::gil_scoped_release release;
                *vec = tok.encode(text, allowed_special);
            }
            size_t shape[1] = { vec->size() };
            nb::capsule owner(vec, [](void* p) noexcept {
                delete reinterpret_cast<std::vector<int32_t>*>(p);
            });
            return nb::ndarray<nb::numpy, int32_t, nb::ndim<1>>(vec->data(), 1, shape, owner);
        }, "text"_a, "allowed_special"_a = true)
        .def("encode_batch", [](const BPETokenizer& tok, const std::vector<std::string>& texts, bool allowed_special) {
            size_t n = texts.size();
            std::vector<std::vector<int32_t>> results(n);
            if (n == 0) {
                return results;
            }
            {
                nb::gil_scoped_release release;
                unsigned int hw = std::thread::hardware_concurrency();
                size_t num_threads = (hw > 0) ? static_cast<size_t>(hw) : 4;
                if (n < num_threads * 4) {
                    for (size_t i = 0; i < n; ++i) {
                        results[i] = tok.encode(texts[i], allowed_special);
                    }
                } else {
                    std::vector<std::thread> workers;
                    workers.reserve(num_threads);
                    for (size_t t = 0; t < num_threads; ++t) {
                        size_t start = (t * n) / num_threads;
                        size_t end = ((t + 1) * n) / num_threads;
                        workers.emplace_back([&tok, &texts, &results, allowed_special, start, end]() {
                            for (size_t i = start; i < end; ++i) {
                                results[i] = tok.encode(texts[i], allowed_special);
                            }
                        });
                    }
                    for (auto& w : workers) {
                        if (w.joinable()) w.join();
                    }
                }
            }
            return results;
        }, "texts"_a, "allowed_special"_a = true)
        .def("decode", [](const BPETokenizer& tok, const std::vector<int32_t>& tokens) {
            std::string out;
            {
                nb::gil_scoped_release release;
                out = tok.decode(tokens);
            }
            return out;
        }, "tokens"_a)
        .def("get_vocab_size", &BPETokenizer::get_vocab_size)
        .def("get_token_string", &BPETokenizer::get_token_string, "id"_a)
        .def("save", &BPETokenizer::save, "filepath"_a)
        .def("load", &BPETokenizer::load, "filepath"_a);
}
