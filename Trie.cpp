#include "Trie.h"

Trie::Trie() : root(new TrieNode()) {}

Trie::~Trie() {
    delete_node(root);
}

void Trie::delete_node(TrieNode* node) {
    if (!node) return;
    for (auto& pair : node->children) {
        delete_node(pair.second);
    }
    delete node;
}

void Trie::insert(const std::string& word, int token_id) {
    TrieNode* curr = root;
    for (char c : word) {
        if (curr->children.find(c) == curr->children.end()) {
            curr->children[c] = new TrieNode();
        }
        curr = curr->children[c];
    }
    curr->token_id = token_id;
}

int Trie::longest_prefix_match(const std::string& text, size_t start_idx, size_t& match_len) const {
    TrieNode* curr = root;
    int longest_id = -1;
    match_len = 0;
    for (size_t i = start_idx; i < text.size(); ++i) {
        char c = text[i];
        auto it = curr->children.find(c);
        if (it == curr->children.end()) {
            break;
        }
        curr = it->second;
        if (curr->token_id != -1) {
            longest_id = curr->token_id;
            match_len = i - start_idx + 1;
        }
    }
    return longest_id;
}

void Trie::clear() {
    delete_node(root);
    root = new TrieNode();
}
