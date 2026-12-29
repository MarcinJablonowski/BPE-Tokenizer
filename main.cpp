#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono>
#include <string>
#include <vector>
#include "BPETokenizer.h"

int main(int argc, char* argv[]) {
    std::string input_path;
    std::string model_path;
    std::string sample_text;
    int32_t target_vocab = 1024;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--train" && i + 1 < argc) {
            input_path = argv[++i];
        } else if (arg == "--vocab-size" && i + 1 < argc) {
            target_vocab = std::stoi(argv[++i]);
        } else if (arg == "--save" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--encode" && i + 1 < argc) {
            sample_text = argv[++i];
        }
    }

    std::string corpus;
    if (!input_path.empty()) {
        std::ifstream file(input_path, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Failed to open input file: " << input_path << "\n";
            return 1;
        }
        std::ostringstream ss;
        ss << file.rdbuf();
        corpus = ss.str();
        std::cout << "Loaded corpus: " << corpus.size() << " bytes\n";
    } else {
        corpus =
            "The quick brown fox jumps over the lazy dog.\n"
            "Byte Pair Encoding (BPE) is a subword tokenization algorithm widely used in large language models.\n"
            "To be, or not to be, that is the question.\n"
            "Polish UTF-8 sample: Zażółć gęślą jaźń.\n";
    }

    BPETokenizer tokenizer;
    tokenizer.set_parallel(true);

    auto start = std::chrono::high_resolution_clock::now();
    tokenizer.train(corpus, target_vocab);
    auto end = std::chrono::high_resolution_clock::now();
    double seconds = std::chrono::duration<double>(end - start).count();

    std::cout << "Training completed in " << seconds << " s. Vocab size: "
              << tokenizer.get_vocab_size() << "\n";

    tokenizer.add_special_token("<|endoftext|>");
    tokenizer.add_special_token("<pad>");

    if (!model_path.empty()) {
        if (!tokenizer.save(model_path)) {
            std::cerr << "Failed to save model to: " << model_path << "\n";
            return 1;
        }
        std::cout << "Saved model to: " << model_path << "\n";
    }

    if (sample_text.empty()) {
        sample_text = "The quick brown fox jumps over the lazy dog.<|endoftext|>";
    }

    std::vector<int32_t> tokens = tokenizer.encode(sample_text);
    std::string decoded = tokenizer.decode(tokens);

    std::cout << "Tokens count: " << tokens.size() << "\n";
    std::cout << "Round-trip match: " << (sample_text == decoded ? "Yes" : "No") << "\n";

    return sample_text == decoded ? 0 : 1;
}
