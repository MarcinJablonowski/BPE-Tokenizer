#pragma once
#include <unordered_map>
#include <string>

class Trie {
private:
    struct TrieNode {
        std::unordered_map<char, TrieNode*> children;
        int token_id = -1;
    };
    TrieNode* root;
    void delete_node(TrieNode* node);

public:
    Trie();
    ~Trie();
    void insert(const std::string& word, int token_id);
    int longest_prefix_match(const std::string& text, size_t start_idx, size_t& match_len) const;
    void clear();
};
