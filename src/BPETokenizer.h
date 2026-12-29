#pragma once

#include <vector>
#include <string>
#include <string_view>
#include <unordered_map>
#include <cstdint>
#include "Trie.h"

class BPETokenizer {
public:
    struct PairHash {
        std::size_t operator()(const std::pair<int32_t, int32_t>& p) const noexcept {
            return (static_cast<std::size_t>(static_cast<uint32_t>(p.first)) << 32) ^ static_cast<uint32_t>(p.second);
        }
    };

    struct MergeRule {
        int32_t token_id;
        int32_t rank;
    };

    struct MergeSlot {
        uint64_t key;
        int32_t token_id;
        int32_t rank;
    };

private:
    int32_t m_vocab_size = 256;
    bool m_parallel = true;

    std::vector<std::pair<int32_t, int32_t>> m_merges;
    std::unordered_map<std::pair<int32_t, int32_t>, MergeRule, PairHash> m_merge_rules;
    std::vector<MergeSlot> m_merge_table;
    size_t m_merge_mask = 0;

    std::unordered_map<int32_t, std::string> m_vocab_decoding;
    std::unordered_map<std::string, int32_t> m_special_tokens;
    std::unordered_map<int32_t, std::string> m_special_decoding;
    Trie m_special_trie;

    void build_special_trie();
    void rebuild_merge_table();
    const MergeSlot* find_merge_rule(int32_t a, int32_t b) const noexcept;
    void encode_chunk_into(std::string_view chunk, std::vector<int32_t>& out, std::vector<int32_t>& scratch) const;
    std::vector<int32_t> encode_chunk(std::string_view chunk) const;
    std::vector<int32_t> encode_serial(std::string_view text, bool allowed_special) const;

public:
    BPETokenizer();
    ~BPETokenizer() = default;

    void set_parallel(bool enable);
    bool is_parallel() const;

    void train(std::string_view text, int32_t target_vocab_size, int64_t min_frequency = 1);
    bool train_from_file(
        const std::string& filepath,
        int32_t target_vocab_size,
        size_t chunk_bytes = 64 * 1024 * 1024,
        int64_t min_frequency = 1
    );
    void add_special_token(const std::string& token);

    std::vector<int32_t> encode(std::string_view text, bool allowed_special = true) const;
    std::vector<int64_t> encode_int64(std::string_view text, bool allowed_special = true) const;

    size_t encode_to(std::string_view text, int32_t* out_buffer, size_t max_tokens, bool allowed_special = true) const;
    size_t encode_to(std::string_view text, int64_t* out_buffer, size_t max_tokens, bool allowed_special = true) const;

    std::string decode(const int32_t* tokens, size_t count) const;
    std::string decode(const int64_t* tokens, size_t count) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string decode(const std::vector<int64_t>& ids) const;

    int32_t get_vocab_size() const;
    std::string get_token_string(int32_t id) const;

    bool save(const std::string& filepath) const;
    bool load(const std::string& filepath);
};
