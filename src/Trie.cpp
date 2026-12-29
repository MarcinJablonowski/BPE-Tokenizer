#include "Trie.h"

Trie::Trie() {
    clear();
}

void Trie::insert(std::string_view word, int32_t token_id) {
    if (m_nodes.empty()) {
        m_nodes.emplace_back();
    }
    uint32_t curr = 0;
    for (char c : word) {
        auto it = m_nodes[curr].children.find(c);
        if (it == m_nodes[curr].children.end()) {
            uint32_t next_idx = static_cast<uint32_t>(m_nodes.size());
            m_nodes.emplace_back();
            m_nodes[curr].children[c] = next_idx;
            curr = next_idx;
        } else {
            curr = it->second;
        }
    }
    m_nodes[curr].token_id = token_id;
}

int32_t Trie::longest_prefix_match(std::string_view text, size_t start_idx, size_t& match_len) const {
    if (m_nodes.empty()) {
        match_len = 0;
        return -1;
    }
    uint32_t curr = 0;
    int32_t longest_id = -1;
    match_len = 0;
    for (size_t i = start_idx; i < text.size(); ++i) {
        char c = text[i];
        auto it = m_nodes[curr].children.find(c);
        if (it == m_nodes[curr].children.end()) {
            break;
        }
        curr = it->second;
        if (m_nodes[curr].token_id != -1) {
            longest_id = m_nodes[curr].token_id;
            match_len = i - start_idx + 1;
        }
    }
    return longest_id;
}

void Trie::clear() {
    m_nodes.clear();
    m_nodes.emplace_back();
}
