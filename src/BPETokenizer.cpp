#include "BPETokenizer.h"
#include <fstream>
#include <algorithm>
#include <queue>
#include <thread>
#include <cstring>
#include <limits>

static constexpr uint64_t kEmptyMergeKey = std::numeric_limits<uint64_t>::max();

static inline uint64_t pack_pair_key(int32_t a, int32_t b) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

static inline uint64_t mix_u64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static inline uint64_t fnv1a_hash(std::string_view sv) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (char c : sv) {
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

static inline bool is_whitespace_char(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static inline bool is_alnum_or_utf8_char(char c) {
    unsigned char uc = static_cast<unsigned char>(c);
    return (uc >= 128) || (uc >= '0' && uc <= '9') || (uc >= 'a' && uc <= 'z') || (uc >= 'A' && uc <= 'Z');
}

template <typename EmitFn>
static void pretokenize_text(std::string_view text, EmitFn&& emit) {
    size_t i = 0;
    while (i < text.size()) {
        size_t start = i;
        if (text[i] == ' ' && i + 1 < text.size() && is_alnum_or_utf8_char(text[i + 1])) {
            i += 2;
            while (i < text.size() && is_alnum_or_utf8_char(text[i])) {
                i++;
            }
        } else if (is_whitespace_char(text[i])) {
            i++;
            while (i < text.size() && is_whitespace_char(text[i])) {
                if (text[i] == ' ' && i + 1 < text.size() && is_alnum_or_utf8_char(text[i + 1])) {
                    break;
                }
                i++;
            }
        } else if (is_alnum_or_utf8_char(text[i])) {
            i++;
            while (i < text.size() && is_alnum_or_utf8_char(text[i])) {
                i++;
            }
        } else {
            i++;
        }
        emit(text.substr(start, i - start));
    }
}

namespace {

struct TrainNode {
    int32_t token_id;
    int32_t prev;
    int32_t next;
    int64_t freq;
};

struct TrainOccurrence {
    int32_t word_index;
    int32_t node_index;
};

struct TrainHeapItem {
    int64_t count;
    std::pair<int32_t, int32_t> pair;

    bool operator<(const TrainHeapItem& other) const noexcept {
        if (count != other.count) {
            return count < other.count;
        }
        return pair > other.pair;
    }
};

struct EncodeNode {
    int32_t token_id;
    int32_t prev;
    int32_t next;
};

struct EncodeHeapItem {
    int32_t rank;
    int32_t left_idx;
    int32_t left_tok;
    int32_t right_tok;

    bool operator>(const EncodeHeapItem& other) const noexcept {
        if (rank != other.rank) {
            return rank > other.rank;
        }
        return left_idx > other.left_idx;
    }
};

struct WordCacheEntry {
    uint64_t hash = 0;
    std::string_view key;
    uint32_t offset = 0;
    uint32_t len = 0;
    bool valid = false;
};

}

BPETokenizer::BPETokenizer() : m_vocab_size(256), m_parallel(true) {
    for (int32_t i = 0; i < 256; ++i) {
        m_vocab_decoding[i] = std::string(1, static_cast<char>(static_cast<unsigned char>(i)));
    }
}

void BPETokenizer::set_parallel(bool enable) {
    m_parallel = enable;
}

bool BPETokenizer::is_parallel() const {
    return m_parallel;
}

void BPETokenizer::build_special_trie() {
    m_special_trie.clear();
    for (const auto& kv : m_special_tokens) {
        m_special_trie.insert(kv.first, kv.second);
    }
}

void BPETokenizer::rebuild_merge_table() {
    if (m_merges.empty()) {
        m_merge_table.clear();
        m_merge_mask = 0;
        return;
    }

    size_t cap = 16;
    while (cap < m_merges.size() * 2) {
        cap <<= 1;
    }

    m_merge_table.assign(cap, MergeSlot{kEmptyMergeKey, -1, -1});
    m_merge_mask = cap - 1;

    for (size_t rank = 0; rank < m_merges.size(); ++rank) {
        uint64_t key = pack_pair_key(m_merges[rank].first, m_merges[rank].second);
        size_t idx = static_cast<size_t>(mix_u64(key)) & m_merge_mask;
        while (m_merge_table[idx].key != kEmptyMergeKey) {
            idx = (idx + 1) & m_merge_mask;
        }
        m_merge_table[idx] = MergeSlot{
            key,
            256 + static_cast<int32_t>(rank),
            static_cast<int32_t>(rank)
        };
    }
}

const BPETokenizer::MergeSlot* BPETokenizer::find_merge_rule(int32_t a, int32_t b) const noexcept {
    if (m_merge_table.empty()) {
        return nullptr;
    }
    uint64_t key = pack_pair_key(a, b);
    size_t idx = static_cast<size_t>(mix_u64(key)) & m_merge_mask;
    while (true) {
        const MergeSlot& slot = m_merge_table[idx];
        if (slot.key == key) {
            return &slot;
        }
        if (slot.key == kEmptyMergeKey) {
            return nullptr;
        }
        idx = (idx + 1) & m_merge_mask;
    }
}

void BPETokenizer::add_special_token(const std::string& token) {
    if (m_special_tokens.find(token) != m_special_tokens.end()) {
        return;
    }
    int32_t spec_id = m_vocab_size++;
    m_special_tokens[token] = spec_id;
    m_special_decoding[spec_id] = token;
    m_vocab_decoding[spec_id] = token;
    m_special_trie.insert(token, spec_id);
}

static void run_bpe_merges(
    std::vector<std::vector<TrainNode>>& words,
    int32_t max_merges,
    int64_t min_frequency,
    std::vector<std::pair<int32_t, int32_t>>& merges,
    std::unordered_map<std::pair<int32_t, int32_t>, BPETokenizer::MergeRule, BPETokenizer::PairHash>& merge_rules,
    std::unordered_map<int32_t, std::string>& vocab_decoding
) {
    if (words.empty() || max_merges <= 0) {
        return;
    }

    std::unordered_map<std::pair<int32_t, int32_t>, int64_t, BPETokenizer::PairHash> pair_counts;
    std::unordered_map<std::pair<int32_t, int32_t>, std::vector<TrainOccurrence>, BPETokenizer::PairHash> inverted_index;

    size_t estimated_pairs = std::min<size_t>(words.size() * 4, 4'000'000);
    pair_counts.reserve(estimated_pairs);
    inverted_index.reserve(estimated_pairs);

    int32_t num_words = static_cast<int32_t>(words.size());
    for (int32_t w = 0; w < num_words; ++w) {
        const auto& nodes = words[w];
        int32_t len = static_cast<int32_t>(nodes.size());
        for (int32_t j = 0; j + 1 < len; ++j) {
            std::pair<int32_t, int32_t> pair{nodes[j].token_id, nodes[j + 1].token_id};
            pair_counts[pair] += nodes[j].freq;
            inverted_index[pair].push_back(TrainOccurrence{w, j});
        }
    }

    std::priority_queue<TrainHeapItem> pq;
    for (const auto& [pair, count] : pair_counts) {
        if (count >= min_frequency && count > 0) {
            pq.push(TrainHeapItem{count, pair});
        }
    }

    merges.reserve(static_cast<size_t>(max_merges));
    merge_rules.reserve(static_cast<size_t>(max_merges));

    int32_t current_merge_index = 0;
    while (current_merge_index < max_merges && !pq.empty()) {
        TrainHeapItem top = pq.top();
        pq.pop();

        auto count_it = pair_counts.find(top.pair);
        if (count_it == pair_counts.end() || count_it->second < min_frequency || count_it->second <= 0) {
            continue;
        }
        if (count_it->second != top.count) {
            pq.push(TrainHeapItem{count_it->second, top.pair});
            continue;
        }

        auto idx_it = inverted_index.find(top.pair);
        if (idx_it == inverted_index.end() || idx_it->second.empty()) {
            count_it->second = 0;
            continue;
        }

        std::vector<TrainOccurrence> occurrences = std::move(idx_it->second);
        inverted_index.erase(idx_it);
        count_it->second = 0;

        int32_t token_a = top.pair.first;
        int32_t token_b = top.pair.second;
        int32_t new_token_id = 256 + current_merge_index;

        merges.push_back(top.pair);
        merge_rules[top.pair] = BPETokenizer::MergeRule{new_token_id, current_merge_index};
        vocab_decoding[new_token_id] = vocab_decoding[token_a] + vocab_decoding[token_b];
        ++current_merge_index;

        for (const TrainOccurrence& occ : occurrences) {
            auto& nodes = words[occ.word_index];
            int32_t idx_a = occ.node_index;

            if (nodes[idx_a].token_id != token_a) {
                continue;
            }
            int32_t idx_b = nodes[idx_a].next;
            if (idx_b == -1 || nodes[idx_b].token_id != token_b) {
                continue;
            }

            int64_t freq = nodes[idx_a].freq;
            int32_t prev_idx = nodes[idx_a].prev;
            int32_t next_idx = nodes[idx_b].next;

            if (prev_idx != -1) {
                std::pair<int32_t, int32_t> old_left{nodes[prev_idx].token_id, token_a};
                auto it = pair_counts.find(old_left);
                if (it != pair_counts.end()) {
                    it->second -= freq;
                }
            }

            if (next_idx != -1) {
                std::pair<int32_t, int32_t> old_right{token_b, nodes[next_idx].token_id};
                auto it = pair_counts.find(old_right);
                if (it != pair_counts.end()) {
                    it->second -= freq;
                }
            }

            nodes[idx_a].token_id = new_token_id;
            nodes[idx_a].next = next_idx;
            if (next_idx != -1) {
                nodes[next_idx].prev = idx_a;
            }

            nodes[idx_b].token_id = -1;
            nodes[idx_b].prev = -1;
            nodes[idx_b].next = -1;

            if (prev_idx != -1) {
                std::pair<int32_t, int32_t> new_left{nodes[prev_idx].token_id, new_token_id};
                int64_t updated_count = (pair_counts[new_left] += freq);
                if (updated_count > 0) {
                    inverted_index[new_left].push_back(TrainOccurrence{occ.word_index, prev_idx});
                    if (updated_count >= min_frequency) {
                        pq.push(TrainHeapItem{updated_count, new_left});
                    }
                }
            }

            if (next_idx != -1) {
                std::pair<int32_t, int32_t> new_right{new_token_id, nodes[next_idx].token_id};
                int64_t updated_count = (pair_counts[new_right] += freq);
                if (updated_count > 0) {
                    inverted_index[new_right].push_back(TrainOccurrence{occ.word_index, idx_a});
                    if (updated_count >= min_frequency) {
                        pq.push(TrainHeapItem{updated_count, new_right});
                    }
                }
            }
        }
    }
}

void BPETokenizer::train(std::string_view text, int32_t target_vocab_size, int64_t min_frequency) {
    if (min_frequency < 1) {
        min_frequency = 1;
    }

    m_merges.clear();
    m_merge_rules.clear();
    m_merge_table.clear();
    m_merge_mask = 0;
    m_vocab_decoding.clear();

    for (int32_t i = 0; i < 256; ++i) {
        m_vocab_decoding[i] = std::string(1, static_cast<char>(static_cast<unsigned char>(i)));
    }

    int32_t special_count = static_cast<int32_t>(m_special_tokens.size());
    int32_t max_merges = target_vocab_size - 256 - special_count;

    if (!text.empty() && max_merges > 0) {
        std::unordered_map<std::string_view, int64_t> word_counts;
        pretokenize_text(text, [&](std::string_view w) {
            word_counts[w]++;
        });

        std::vector<std::vector<TrainNode>> words;
        words.reserve(word_counts.size());

        for (const auto& [word_str, freq] : word_counts) {
            if (word_str.size() < 2 || freq < min_frequency) {
                continue;
            }
            std::vector<TrainNode> nodes(word_str.size());
            int32_t len = static_cast<int32_t>(word_str.size());
            for (int32_t j = 0; j < len; ++j) {
                nodes[j] = TrainNode{
                    static_cast<int32_t>(static_cast<unsigned char>(word_str[j])),
                    j - 1,
                    (j + 1 < len) ? (j + 1) : -1,
                    freq
                };
            }
            words.push_back(std::move(nodes));
        }

        word_counts.clear();
        run_bpe_merges(words, max_merges, min_frequency, m_merges, m_merge_rules, m_vocab_decoding);
    }

    int32_t current_id = 256 + static_cast<int32_t>(m_merges.size());
    std::vector<std::string> spec_names;
    spec_names.reserve(m_special_tokens.size());
    for (const auto& kv : m_special_tokens) {
        spec_names.push_back(kv.first);
    }
    m_special_tokens.clear();
    m_special_decoding.clear();
    for (const auto& name : spec_names) {
        m_special_tokens[name] = current_id;
        m_special_decoding[current_id] = name;
        m_vocab_decoding[current_id] = name;
        current_id++;
    }
    m_vocab_size = current_id;
    build_special_trie();
    rebuild_merge_table();
}

bool BPETokenizer::train_from_file(
    const std::string& filepath,
    int32_t target_vocab_size,
    size_t chunk_bytes,
    int64_t min_frequency
) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open()) {
        return false;
    }

    if (chunk_bytes < 4096) {
        chunk_bytes = 4096;
    }
    if (min_frequency < 1) {
        min_frequency = 1;
    }

    m_merges.clear();
    m_merge_rules.clear();
    m_merge_table.clear();
    m_merge_mask = 0;
    m_vocab_decoding.clear();
    for (int32_t i = 0; i < 256; ++i) {
        m_vocab_decoding[i] = std::string(1, static_cast<char>(static_cast<unsigned char>(i)));
    }

    int32_t special_count = static_cast<int32_t>(m_special_tokens.size());
    int32_t max_merges = target_vocab_size - 256 - special_count;

    std::unordered_map<std::string, int64_t> global_counts;
    global_counts.reserve(1 << 16);

    std::string buffer;
    buffer.resize(chunk_bytes);
    std::string leftover;

    while (true) {
        in.read(&buffer[0], static_cast<std::streamsize>(chunk_bytes));
        std::streamsize got = in.gcount();
        if (got <= 0) {
            break;
        }

        std::string_view current_view(buffer.data(), static_cast<size_t>(got));
        std::string combined;
        std::string_view process_view;

        if (!leftover.empty()) {
            combined.reserve(leftover.size() + current_view.size());
            combined.append(leftover);
            combined.append(current_view);
            leftover.clear();
            process_view = combined;
        } else {
            process_view = current_view;
        }

        if (got == static_cast<std::streamsize>(chunk_bytes) && !in.eof()) {
            size_t last_nl = process_view.rfind('\n');
            if (last_nl != std::string_view::npos) {
                leftover.assign(process_view.substr(last_nl + 1));
                process_view = process_view.substr(0, last_nl + 1);
            }
        }

        if (!process_view.empty() && max_merges > 0) {
            std::unordered_map<std::string_view, int64_t> chunk_counts;
            pretokenize_text(process_view, [&](std::string_view w) {
                chunk_counts[w]++;
            });
            for (const auto& [word_sv, freq] : chunk_counts) {
                if (word_sv.size() >= 2) {
                    global_counts[std::string(word_sv)] += freq;
                }
            }
        }
    }

    if (!leftover.empty() && max_merges > 0) {
        std::unordered_map<std::string_view, int64_t> chunk_counts;
        pretokenize_text(leftover, [&](std::string_view w) {
            chunk_counts[w]++;
        });
        for (const auto& [word_sv, freq] : chunk_counts) {
            if (word_sv.size() >= 2) {
                global_counts[std::string(word_sv)] += freq;
            }
        }
    }

    if (!global_counts.empty() && max_merges > 0) {
        std::vector<std::vector<TrainNode>> words;
        words.reserve(global_counts.size());

        for (const auto& [word_str, freq] : global_counts) {
            if (word_str.size() < 2 || freq < min_frequency) {
                continue;
            }
            std::vector<TrainNode> nodes(word_str.size());
            int32_t len = static_cast<int32_t>(word_str.size());
            for (int32_t j = 0; j < len; ++j) {
                nodes[j] = TrainNode{
                    static_cast<int32_t>(static_cast<unsigned char>(word_str[j])),
                    j - 1,
                    (j + 1 < len) ? (j + 1) : -1,
                    freq
                };
            }
            words.push_back(std::move(nodes));
        }

        global_counts.clear();
        std::unordered_map<std::string, int64_t>().swap(global_counts);
        run_bpe_merges(words, max_merges, min_frequency, m_merges, m_merge_rules, m_vocab_decoding);
    }

    int32_t current_id = 256 + static_cast<int32_t>(m_merges.size());
    std::vector<std::string> spec_names;
    spec_names.reserve(m_special_tokens.size());
    for (const auto& kv : m_special_tokens) {
        spec_names.push_back(kv.first);
    }
    m_special_tokens.clear();
    m_special_decoding.clear();
    for (const auto& name : spec_names) {
        m_special_tokens[name] = current_id;
        m_special_decoding[current_id] = name;
        m_vocab_decoding[current_id] = name;
        current_id++;
    }
    m_vocab_size = current_id;
    build_special_trie();
    rebuild_merge_table();
    return true;
}

void BPETokenizer::encode_chunk_into(
    std::string_view chunk,
    std::vector<int32_t>& out,
    std::vector<int32_t>& scratch
) const {
    const size_t n = chunk.size();
    if (n == 0) {
        return;
    }
    if (n == 1) {
        out.push_back(static_cast<unsigned char>(chunk[0]));
        return;
    }
    if (n == 2) {
        int32_t a = static_cast<unsigned char>(chunk[0]);
        int32_t b = static_cast<unsigned char>(chunk[1]);
        const MergeSlot* rule = find_merge_rule(a, b);
        if (rule) {
            out.push_back(rule->token_id);
        } else {
            out.push_back(a);
            out.push_back(b);
        }
        return;
    }

    if (n < 32) {
        scratch.resize(n);
        for (size_t j = 0; j < n; ++j) {
            scratch[j] = static_cast<unsigned char>(chunk[j]);
        }

        size_t len = n;
        while (len >= 2) {
            int32_t min_rank = -1;
            int32_t best_a = -1;
            int32_t best_b = -1;
            int32_t best_token = -1;

            for (size_t j = 0; j + 1 < len; ++j) {
                const MergeSlot* rule = find_merge_rule(scratch[j], scratch[j + 1]);
                if (rule && (min_rank == -1 || rule->rank < min_rank)) {
                    min_rank = rule->rank;
                    best_a = scratch[j];
                    best_b = scratch[j + 1];
                    best_token = rule->token_id;
                }
            }

            if (min_rank == -1) {
                break;
            }

            size_t write_idx = 0;
            for (size_t j = 0; j < len; ++j) {
                if (j + 1 < len && scratch[j] == best_a && scratch[j + 1] == best_b) {
                    scratch[write_idx++] = best_token;
                    ++j;
                } else {
                    scratch[write_idx++] = scratch[j];
                }
            }
            len = write_idx;
        }

        out.insert(out.end(), scratch.data(), scratch.data() + len);
        return;
    }

    std::vector<EncodeNode> nodes(n);
    for (size_t j = 0; j < n; ++j) {
        nodes[j] = EncodeNode{
            static_cast<int32_t>(static_cast<unsigned char>(chunk[j])),
            static_cast<int32_t>(j) - 1,
            (j + 1 < n) ? static_cast<int32_t>(j + 1) : -1
        };
    }

    std::priority_queue<EncodeHeapItem, std::vector<EncodeHeapItem>, std::greater<EncodeHeapItem>> pq;
    for (size_t j = 0; j + 1 < n; ++j) {
        const MergeSlot* rule = find_merge_rule(nodes[j].token_id, nodes[j + 1].token_id);
        if (rule) {
            pq.push(EncodeHeapItem{rule->rank, static_cast<int32_t>(j), nodes[j].token_id, nodes[j + 1].token_id});
        }
    }

    while (!pq.empty()) {
        EncodeHeapItem top = pq.top();
        pq.pop();

        int32_t idx_a = top.left_idx;
        if (nodes[idx_a].token_id != top.left_tok) {
            continue;
        }
        int32_t idx_b = nodes[idx_a].next;
        if (idx_b == -1 || nodes[idx_b].token_id != top.right_tok) {
            continue;
        }

        const MergeSlot* rule = find_merge_rule(top.left_tok, top.right_tok);
        if (!rule || rule->rank != top.rank) {
            continue;
        }

        int32_t prev_idx = nodes[idx_a].prev;
        int32_t next_idx = nodes[idx_b].next;

        nodes[idx_a].token_id = rule->token_id;
        nodes[idx_a].next = next_idx;
        if (next_idx != -1) {
            nodes[next_idx].prev = idx_a;
        }
        nodes[idx_b].token_id = -1;

        if (prev_idx != -1) {
            const MergeSlot* left_rule = find_merge_rule(nodes[prev_idx].token_id, rule->token_id);
            if (left_rule) {
                pq.push(EncodeHeapItem{left_rule->rank, prev_idx, nodes[prev_idx].token_id, rule->token_id});
            }
        }
        if (next_idx != -1) {
            const MergeSlot* right_rule = find_merge_rule(rule->token_id, nodes[next_idx].token_id);
            if (right_rule) {
                pq.push(EncodeHeapItem{right_rule->rank, idx_a, rule->token_id, nodes[next_idx].token_id});
            }
        }
    }

    for (int32_t curr = 0; curr != -1; curr = nodes[curr].next) {
        out.push_back(nodes[curr].token_id);
    }
}

std::vector<int32_t> BPETokenizer::encode_chunk(std::string_view chunk) const {
    std::vector<int32_t> out;
    std::vector<int32_t> scratch;
    out.reserve(chunk.size());
    encode_chunk_into(chunk, out, scratch);
    return out;
}

std::vector<int32_t> BPETokenizer::encode_serial(std::string_view text, bool allowed_special) const {
    std::vector<int32_t> result;
    result.reserve(text.size() / 3 + 16);

    std::vector<int32_t> scratch;
    scratch.reserve(32);

    const bool use_cache = (text.size() >= 1024);
    constexpr size_t kCacheSize = 1u << 14;
    constexpr size_t kCacheMask = kCacheSize - 1;
    constexpr size_t kMaxCacheTokens = 1u << 20;
    constexpr size_t kMaxCachedWordLen = 64;

    std::vector<WordCacheEntry> cache;
    std::vector<int32_t> cache_tokens;
    if (use_cache) {
        cache.resize(kCacheSize);
        cache_tokens.reserve(65536);
    }

    const bool check_special = allowed_special && !m_special_tokens.empty();

    size_t i = 0;
    while (i < text.size()) {
        if (check_special) {
            size_t match_len = 0;
            int32_t spec_id = m_special_trie.longest_prefix_match(text, i, match_len);
            if (spec_id != -1 && match_len > 0) {
                result.push_back(spec_id);
                i += match_len;
                continue;
            }
        }

        size_t start = i;
        if (text[i] == ' ' && i + 1 < text.size() && is_alnum_or_utf8_char(text[i + 1])) {
            i += 2;
            while (i < text.size()) {
                if (check_special) {
                    size_t mlen = 0;
                    if (m_special_trie.longest_prefix_match(text, i, mlen) != -1 && mlen > 0) {
                        break;
                    }
                }
                if (!is_alnum_or_utf8_char(text[i])) {
                    break;
                }
                i++;
            }
        } else if (is_whitespace_char(text[i])) {
            i++;
            while (i < text.size()) {
                if (check_special) {
                    size_t mlen = 0;
                    if (m_special_trie.longest_prefix_match(text, i, mlen) != -1 && mlen > 0) {
                        break;
                    }
                }
                if (!is_whitespace_char(text[i])) {
                    break;
                }
                if (text[i] == ' ' && i + 1 < text.size() && is_alnum_or_utf8_char(text[i + 1])) {
                    break;
                }
                i++;
            }
        } else if (is_alnum_or_utf8_char(text[i])) {
            i++;
            while (i < text.size()) {
                if (check_special) {
                    size_t mlen = 0;
                    if (m_special_trie.longest_prefix_match(text, i, mlen) != -1 && mlen > 0) {
                        break;
                    }
                }
                if (!is_alnum_or_utf8_char(text[i])) {
                    break;
                }
                i++;
            }
        } else {
            i++;
        }

        std::string_view chunk = text.substr(start, i - start);
        if (use_cache && chunk.size() >= 2 && chunk.size() <= kMaxCachedWordLen) {
            uint64_t h = fnv1a_hash(chunk);
            WordCacheEntry& entry = cache[static_cast<size_t>(h) & kCacheMask];
            if (entry.valid && entry.hash == h && entry.key == chunk) {
                const int32_t* ptr = cache_tokens.data() + entry.offset;
                result.insert(result.end(), ptr, ptr + entry.len);
                continue;
            }
            if (cache_tokens.size() + chunk.size() <= kMaxCacheTokens) {
                uint32_t offset = static_cast<uint32_t>(cache_tokens.size());
                encode_chunk_into(chunk, cache_tokens, scratch);
                uint32_t len = static_cast<uint32_t>(cache_tokens.size()) - offset;
                const int32_t* ptr = cache_tokens.data() + offset;
                result.insert(result.end(), ptr, ptr + len);
                entry.hash = h;
                entry.key = chunk;
                entry.offset = offset;
                entry.len = len;
                entry.valid = true;
                continue;
            }
        }

        encode_chunk_into(chunk, result, scratch);
    }

    return result;
}

std::vector<int32_t> BPETokenizer::encode(std::string_view text, bool allowed_special) const {
    if (text.empty()) return {};

    unsigned int num_threads = m_parallel ? std::thread::hardware_concurrency() : 1;
    if (num_threads <= 1 || text.size() < 65536) {
        return encode_serial(text, allowed_special);
    }

    std::vector<size_t> chunk_boundaries(num_threads + 1);
    chunk_boundaries[0] = 0;
    chunk_boundaries[num_threads] = text.size();

    for (size_t t = 1; t < num_threads; ++t) {
        size_t approx = (t * text.size()) / num_threads;
        while (approx < text.size() && text[approx] != '\n') {
            approx++;
        }
        if (approx < text.size()) {
            approx++;
        }
        chunk_boundaries[t] = approx;
    }

    std::vector<std::vector<int32_t>> thread_results(num_threads);
    std::vector<std::thread> workers;
    workers.reserve(num_threads);

    for (size_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([this, &text, allowed_special, t, &chunk_boundaries, &thread_results]() {
            size_t start = chunk_boundaries[t];
            size_t end = chunk_boundaries[t + 1];
            if (start < end) {
                std::string_view slice = text.substr(start, end - start);
                thread_results[t] = this->encode_serial(slice, allowed_special);
            }
        });
    }

    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }

    size_t total_tokens = 0;
    for (const auto& res : thread_results) {
        total_tokens += res.size();
    }

    std::vector<int32_t> result;
    result.reserve(total_tokens);
    for (auto& res : thread_results) {
        result.insert(result.end(), res.begin(), res.end());
    }

    return result;
}

std::vector<int64_t> BPETokenizer::encode_int64(std::string_view text, bool allowed_special) const {
    std::vector<int32_t> tokens = encode(text, allowed_special);
    std::vector<int64_t> result(tokens.size());
    for (size_t idx = 0; idx < tokens.size(); ++idx) {
        result[idx] = static_cast<int64_t>(tokens[idx]);
    }
    return result;
}

size_t BPETokenizer::encode_to(std::string_view text, int32_t* out_buffer, size_t max_tokens, bool allowed_special) const {
    std::vector<int32_t> tokens = encode(text, allowed_special);
    size_t count = std::min(tokens.size(), max_tokens);
    std::memcpy(out_buffer, tokens.data(), count * sizeof(int32_t));
    return count;
}

size_t BPETokenizer::encode_to(std::string_view text, int64_t* out_buffer, size_t max_tokens, bool allowed_special) const {
    std::vector<int32_t> tokens = encode(text, allowed_special);
    size_t count = std::min(tokens.size(), max_tokens);
    for (size_t idx = 0; idx < count; ++idx) {
        out_buffer[idx] = static_cast<int64_t>(tokens[idx]);
    }
    return count;
}

std::string BPETokenizer::decode(const int32_t* tokens, size_t count) const {
    std::string result;
    for (size_t idx = 0; idx < count; ++idx) {
        int32_t id = tokens[idx];
        auto it_spec = m_special_decoding.find(id);
        if (it_spec != m_special_decoding.end()) {
            result += it_spec->second;
            continue;
        }
        auto it = m_vocab_decoding.find(id);
        if (it != m_vocab_decoding.end()) {
            result += it->second;
            continue;
        }
        if (id >= 0 && id < 256) {
            result += static_cast<char>(static_cast<unsigned char>(id));
        }
    }
    return result;
}

std::string BPETokenizer::decode(const int64_t* tokens, size_t count) const {
    std::string result;
    for (size_t idx = 0; idx < count; ++idx) {
        int32_t id = static_cast<int32_t>(tokens[idx]);
        auto it_spec = m_special_decoding.find(id);
        if (it_spec != m_special_decoding.end()) {
            result += it_spec->second;
            continue;
        }
        auto it = m_vocab_decoding.find(id);
        if (it != m_vocab_decoding.end()) {
            result += it->second;
            continue;
        }
        if (id >= 0 && id < 256) {
            result += static_cast<char>(static_cast<unsigned char>(id));
        }
    }
    return result;
}

std::string BPETokenizer::decode(const std::vector<int32_t>& ids) const {
    return decode(ids.data(), ids.size());
}

std::string BPETokenizer::decode(const std::vector<int64_t>& ids) const {
    return decode(ids.data(), ids.size());
}

int32_t BPETokenizer::get_vocab_size() const {
    return m_vocab_size;
}

std::string BPETokenizer::get_token_string(int32_t id) const {
    auto it_spec = m_special_decoding.find(id);
    if (it_spec != m_special_decoding.end()) {
        return it_spec->second;
    }
    auto it = m_vocab_decoding.find(id);
    if (it != m_vocab_decoding.end()) {
        return it->second;
    }
    if (id >= 0 && id < 256) {
        return std::string(1, static_cast<char>(static_cast<unsigned char>(id)));
    }
    return "";
}

bool BPETokenizer::save(const std::string& filepath) const {
    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) return false;

    uint32_t magic = 0x544F4B42;
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&m_vocab_size), sizeof(m_vocab_size));

    uint32_t merges_count = static_cast<uint32_t>(m_merges.size());
    out.write(reinterpret_cast<const char*>(&merges_count), sizeof(merges_count));
    for (const auto& p : m_merges) {
        out.write(reinterpret_cast<const char*>(&p.first), sizeof(p.first));
        out.write(reinterpret_cast<const char*>(&p.second), sizeof(p.second));
    }

    uint32_t vocab_count = static_cast<uint32_t>(m_vocab_decoding.size());
    out.write(reinterpret_cast<const char*>(&vocab_count), sizeof(vocab_count));
    for (const auto& kv : m_vocab_decoding) {
        out.write(reinterpret_cast<const char*>(&kv.first), sizeof(kv.first));
        uint32_t str_len = static_cast<uint32_t>(kv.second.size());
        out.write(reinterpret_cast<const char*>(&str_len), sizeof(str_len));
        if (str_len > 0) {
            out.write(kv.second.data(), str_len);
        }
    }

    uint32_t spec_count = static_cast<uint32_t>(m_special_tokens.size());
    out.write(reinterpret_cast<const char*>(&spec_count), sizeof(spec_count));
    for (const auto& kv : m_special_tokens) {
        uint32_t str_len = static_cast<uint32_t>(kv.first.size());
        out.write(reinterpret_cast<const char*>(&str_len), sizeof(str_len));
        if (str_len > 0) {
            out.write(kv.first.data(), str_len);
        }
        out.write(reinterpret_cast<const char*>(&kv.second), sizeof(kv.second));
    }

    return true;
}

bool BPETokenizer::load(const std::string& filepath) {
    constexpr uint32_t kMaxCount = 10'000'000;
    constexpr uint32_t kMaxStringLen = 16'777'216;

    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open()) return false;

    uint32_t magic = 0;
    if (!in.read(reinterpret_cast<char*>(&magic), sizeof(magic)) || magic != 0x544F4B42) {
        return false;
    }

    int32_t vocab_size = 0;
    if (!in.read(reinterpret_cast<char*>(&vocab_size), sizeof(vocab_size)) || vocab_size < 256) {
        return false;
    }

    uint32_t merges_count = 0;
    if (!in.read(reinterpret_cast<char*>(&merges_count), sizeof(merges_count)) || merges_count > kMaxCount) {
        return false;
    }

    std::vector<std::pair<int32_t, int32_t>> merges(merges_count);
    std::unordered_map<std::pair<int32_t, int32_t>, MergeRule, PairHash> merge_rules;
    merge_rules.reserve(merges_count);
    for (uint32_t idx = 0; idx < merges_count; ++idx) {
        if (!in.read(reinterpret_cast<char*>(&merges[idx].first), sizeof(merges[idx].first)) ||
            !in.read(reinterpret_cast<char*>(&merges[idx].second), sizeof(merges[idx].second))) {
            return false;
        }
        int32_t rule_id = 256 + static_cast<int32_t>(idx);
        merge_rules[merges[idx]] = { rule_id, static_cast<int32_t>(idx) };
    }

    uint32_t vocab_count = 0;
    if (!in.read(reinterpret_cast<char*>(&vocab_count), sizeof(vocab_count)) || vocab_count > kMaxCount) {
        return false;
    }

    std::unordered_map<int32_t, std::string> vocab_decoding;
    vocab_decoding.reserve(vocab_count);
    for (uint32_t idx = 0; idx < vocab_count; ++idx) {
        int32_t id = 0;
        uint32_t str_len = 0;
        if (!in.read(reinterpret_cast<char*>(&id), sizeof(id)) ||
            !in.read(reinterpret_cast<char*>(&str_len), sizeof(str_len)) ||
            str_len > kMaxStringLen) {
            return false;
        }
        std::string s(str_len, '\0');
        if (str_len > 0 && !in.read(&s[0], str_len)) {
            return false;
        }
        vocab_decoding[id] = std::move(s);
    }

    uint32_t spec_count = 0;
    if (!in.read(reinterpret_cast<char*>(&spec_count), sizeof(spec_count)) || spec_count > kMaxCount) {
        return false;
    }

    std::unordered_map<std::string, int32_t> special_tokens;
    std::unordered_map<int32_t, std::string> special_decoding;
    special_tokens.reserve(spec_count);
    special_decoding.reserve(spec_count);
    for (uint32_t idx = 0; idx < spec_count; ++idx) {
        uint32_t str_len = 0;
        if (!in.read(reinterpret_cast<char*>(&str_len), sizeof(str_len)) || str_len > kMaxStringLen) {
            return false;
        }
        std::string s(str_len, '\0');
        if (str_len > 0 && !in.read(&s[0], str_len)) {
            return false;
        }
        int32_t id = 0;
        if (!in.read(reinterpret_cast<char*>(&id), sizeof(id))) {
            return false;
        }
        special_decoding[id] = s;
        special_tokens[std::move(s)] = id;
    }

    m_vocab_size = vocab_size;
    m_merges = std::move(merges);
    m_merge_rules = std::move(merge_rules);
    m_vocab_decoding = std::move(vocab_decoding);
    m_special_tokens = std::move(special_tokens);
    m_special_decoding = std::move(special_decoding);
    build_special_trie();
    rebuild_merge_table();
    return true;
}
