#pragma once

#include <vector>
#include <string_view>
#include <unordered_map>
#include <cstdint>

class Trie {
private:
    struct Node {
        int32_t token_id = -1;
        std::unordered_map<char, uint32_t> children;
    };

    std::vector<Node> m_nodes;

public:
    Trie();
    ~Trie() = default;

    void insert(std::string_view word, int32_t token_id);
    int32_t longest_prefix_match(std::string_view text, size_t start_idx, size_t& match_len) const;
    void clear();
};
