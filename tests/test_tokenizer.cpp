#include <iostream>
#include <fstream>
#include <cstdio>
#include <string>
#include <vector>
#include <chrono>
#include "BPETokenizer.h"

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::cerr << "[FAIL] " << msg << " (" << #cond << ")" << "\n";   \
            return 1;                                                         \
        }                                                                     \
    } while (0)

int main() {
    std::cout << "[Tokenizer Test] Starting BPE Tokenizer test suite...\n";

    std::string training_corpus =
        "The quick brown fox jumps over the lazy dog. "
        "A journey of a thousand miles begins with a single step. "
        "To be, or not to be, that is the question: "
        "Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune, "
        "Or to take arms against a sea of troubles and by opposing end them.\n"
        "In a hole in the ground there lived a hobbit. "
        "Not a nasty, dirty, wet hole, filled with the ends of worms and an oozy smell, "
        "nor yet a dry, bare, sandy hole with nothing in it to sit down on or to eat: "
        "it was a hobbit-hole, and that means comfort.\n"
        "123 + 456 = 579! Precision & recall in machine learning models.\n"
        "Polish sample: Zażółć gęślą jaźń.\n";

    BPETokenizer tokenizer;
    tokenizer.set_parallel(true);

    int32_t target_vocab = 400;
    auto t0 = std::chrono::high_resolution_clock::now();
    tokenizer.train(training_corpus, target_vocab);
    auto t1 = std::chrono::high_resolution_clock::now();
    double train_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "[Tokenizer Test] Trained in " << train_time_ms
              << " ms. Vocab size: " << tokenizer.get_vocab_size() << "\n";

    CHECK(tokenizer.get_vocab_size() >= 256, "vocab size >= 256");

    std::vector<std::string> test_cases = {
        "The quick brown fox jumps over the lazy dog.",
        "Line 1\n  Line 2 with   multiple spaces\tand a tab.\nLine 3.",
        "Whether 'tis nobler in the mind to suffer the slings and arrows...",
        "Calculations: (100 * 25) / 5 = 500.",
        "Polish diacritics: Zażółć gęślą jaźń.",
        "Single word",
        "   Leading and trailing spaces   \n\n\t",
        "A",
        ""
    };

    for (const auto& sample : test_cases) {
        std::vector<int32_t> tokens = tokenizer.encode(sample);
        std::vector<int64_t> tokens64 = tokenizer.encode_int64(sample);
        CHECK(tokens.size() == tokens64.size(), "encode vs encode_int64 length");
        std::string decoded = tokenizer.decode(tokens);
        CHECK(decoded == sample, "round-trip encode/decode");
    }
    std::cout << "[PASS] Lossless round-trip (" << test_cases.size() << " cases)\n";

    tokenizer.add_special_token("<|endoftext|>");
    tokenizer.add_special_token("<pad>");

    std::string text_with_special = "First sentence.<|endoftext|>Second sentence.<pad>";
    std::vector<int32_t> tokens_special = tokenizer.encode(text_with_special, true);
    std::vector<int32_t> tokens_literal = tokenizer.encode(text_with_special, false);
    CHECK(tokenizer.decode(tokens_special) == text_with_special, "special token round-trip");
    CHECK(tokens_literal.size() >= tokens_special.size(), "allowed_special=false splits special tokens");
    CHECK(tokenizer.decode(tokens_literal) == text_with_special, "literal special token round-trip");
    std::cout << "[PASS] Special tokens (allowed_special true/false)\n";

    std::string large_text;
    large_text.reserve(100000);
    while (large_text.size() < 90000) {
        large_text += training_corpus;
    }
    tokenizer.set_parallel(false);
    auto serial_tokens = tokenizer.encode(large_text, true);
    tokenizer.set_parallel(true);
    auto parallel_tokens = tokenizer.encode(large_text, true);
    CHECK(serial_tokens == parallel_tokens, "parallel encode matches serial encode");
    CHECK(tokenizer.decode(parallel_tokens) == large_text, "parallel encode round-trip");
    std::cout << "[PASS] Parallel vs serial encode parity\n";

    int32_t buffer_i32[512];
    int64_t buffer_i64[512];
    std::string sample_buf = "Testing zero-copy direct buffer encoding for DataLoader integration.";
    size_t count_i32 = tokenizer.encode_to(sample_buf, buffer_i32, 512);
    size_t count_i64 = tokenizer.encode_to(sample_buf, buffer_i64, 512);
    CHECK(count_i32 == count_i64 && count_i32 > 0, "encode_to counts match");
    CHECK(tokenizer.decode(buffer_i32, count_i32) == sample_buf, "decode int32 buffer");
    CHECK(tokenizer.decode(buffer_i64, count_i64) == sample_buf, "decode int64 buffer");
    std::cout << "[PASS] Direct buffer encoding (encode_to)\n";

    std::string model_path = "test_tokenizer_model.tok";
    CHECK(tokenizer.save(model_path), "save model");

    BPETokenizer loaded_tok;
    CHECK(loaded_tok.load(model_path), "load model");
    CHECK(loaded_tok.get_vocab_size() == tokenizer.get_vocab_size(), "loaded vocab size");

    std::string test_compare = "Compare encoding between original and loaded tokenizer models.";
    auto orig_tokens = tokenizer.encode(test_compare);
    auto loaded_tokens = loaded_tok.encode(test_compare);
    CHECK(orig_tokens == loaded_tokens, "loaded model matches original");
    CHECK(loaded_tok.decode(loaded_tokens) == test_compare, "loaded model round-trip");

    std::string corrupt_path = "test_corrupt_model.tok";
    {
        std::ofstream out(corrupt_path, std::ios::binary);
        uint32_t magic = 0x544F4B42;
        int32_t bad_vocab = 512;
        uint32_t huge_merges = 500;
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&bad_vocab), sizeof(bad_vocab));
        out.write(reinterpret_cast<const char*>(&huge_merges), sizeof(huge_merges));
    }
    BPETokenizer corrupt_tok;
    CHECK(!corrupt_tok.load(corrupt_path), "corrupted model rejected");
    CHECK(corrupt_tok.get_vocab_size() == 256, "failed load preserves existing state");

    std::remove(model_path.c_str());
    std::remove(corrupt_path.c_str());
    std::cout << "[PASS] Save / Load & corrupt file rejection\n";

    std::string long_word(500, 'a');
    for (size_t i = 1; i < long_word.size(); i += 7) {
        long_word[i] = 'b';
    }
    auto long_tokens = tokenizer.encode(long_word);
    CHECK(tokenizer.decode(long_tokens) == long_word, "long word heap encode round-trip");

    BPETokenizer minfreq_tok;
    std::string freq_corpus = "common common common common rareonce";
    minfreq_tok.train(freq_corpus, 320, 3);
    CHECK(minfreq_tok.get_vocab_size() >= 256, "min_frequency vocab >= 256");
    CHECK(minfreq_tok.decode(minfreq_tok.encode(freq_corpus)) == freq_corpus, "min_frequency round-trip");
    std::cout << "[PASS] Long-word O(L log L) path & min_frequency filtering\n";

    std::cout << "[Tokenizer Test] ALL TEST SUITES PASSED!\n";
    return 0;
}
