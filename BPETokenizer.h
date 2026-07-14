#pragma once
#include <vector>
#include <string>
#include <unordered_map>
#include "Trie.h"

class BPETokenizer {
private:
    int m_vocab_size;
    bool m_parallel;

    struct PairHash {
        std::size_t operator()(const std::pair<int, int>& p) const {
            return (static_cast<std::size_t>(p.first) << 16) ^ p.second;
        }
    };

    std::vector<std::pair<int, int>> merges;
    std::unordered_map<std::pair<int, int>, int, PairHash> merge_rules;
    std::unordered_map<int, std::string> vocab_decoding;
    std::unordered_map<std::string, int> special_tokens;
    std::unordered_map<int, std::string> special_decoding;
    Trie trie;

    void build_trie();

public:
    BPETokenizer();
    ~BPETokenizer();

    void set_parallel(bool enable);
    bool is_parallel() const;

    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& ids) const;

    void train(const std::string& text, int target_vocab_size);
    void add_special_token(const std::string& token);

    int get_vocab_size() const;
    std::string get_token_string(int id) const;
};
