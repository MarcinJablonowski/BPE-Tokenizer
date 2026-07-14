#include "BPETokenizer.h"
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>

BPETokenizer::BPETokenizer() : m_vocab_size(256), m_parallel(true) {}

BPETokenizer::~BPETokenizer() {}

void BPETokenizer::set_parallel(bool enable) {
    m_parallel = enable;
}

bool BPETokenizer::is_parallel() const {
    return m_parallel;
}

void BPETokenizer::build_trie() {
    trie.clear();
    for (const auto& kv : vocab_decoding) {
        trie.insert(kv.second, kv.first);
    }
    for (const auto& kv : special_tokens) {
        trie.insert(kv.first, kv.second);
    }
}

std::vector<int> BPETokenizer::encode(const std::string& text) const {
    std::vector<int> result;
    size_t i = 0;
    while (i < text.size()) {
        size_t match_len = 0;
        int token_id = trie.longest_prefix_match(text, i, match_len);
        if (token_id != -1 && match_len > 0) {
            result.push_back(token_id);
            i += match_len;
        } else {
            result.push_back(static_cast<unsigned char>(text[i]));
            i += 1;
        }
    }
    return result;
}

std::string BPETokenizer::decode(const std::vector<int>& ids) const {
    std::string result;
    for (int id : ids) {
        auto it = vocab_decoding.find(id);
        if (it != vocab_decoding.end()) {
            result += it->second;
        } else {
            auto it_spec = special_decoding.find(id);
            if (it_spec != special_decoding.end()) {
                result += it_spec->second;
            } else if (id >= 0 && id < 256) {
                result += static_cast<char>(id);
            }
        }
    }
    return result;
}

void BPETokenizer::train(const std::string& text, int target_vocab_size) {
    merges.clear();
    merge_rules.clear();
    vocab_decoding.clear();
    special_tokens.clear();
    special_decoding.clear();

    int current_vocab_size = 256;
    for (int i = 0; i < 256; ++i) {
        vocab_decoding[i] = std::string(1, static_cast<char>(i));
    }

    if (target_vocab_size <= 256) {
        m_vocab_size = 256;
        build_trie();
        return;
    }

    struct Word {
        std::vector<int> ids;
        int count;
    };
    std::vector<Word> words;
    std::unordered_map<std::string, int> word_counts;

    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) {
            i++;
        }
        if (i >= text.size()) break;

        unsigned char c = text[i];
        if (c < 128 && !std::isalnum(c)) {
            word_counts[std::string(1, c)]++;
            i++;
        } else {
            size_t start = i;
            while (i < text.size()) {
                unsigned char curr = text[i];
                if (curr == ' ' || curr == '\t' || curr == '\n' || curr == '\r') {
                    break;
                }
                if (curr < 128 && !std::isalnum(curr)) {
                    break;
                }
                i++;
            }
            word_counts[text.substr(start, i - start)]++;
        }
    }

    words.reserve(word_counts.size());
    for (const auto& pair : word_counts) {
        Word w;
        w.count = pair.second;
        w.ids.reserve(pair.first.size());
        for (char c : pair.first) {
            w.ids.push_back(static_cast<unsigned char>(c));
        }
        words.push_back(std::move(w));
    }

    int num_threads = m_parallel ? std::thread::hardware_concurrency() : 1;
    if (num_threads < 1) num_threads = 1;
    if (words.size() < 1000) num_threads = 1;

    std::pair<int, int> best_pair = {-1, -1};
    int new_id = -1;

    struct Worker {
        std::thread t;
        std::mutex mtx;
        std::condition_variable cv;
        int command = 0;
        bool done = true;
        size_t start = 0;
        size_t end = 0;
        std::unordered_map<std::pair<int, int>, int, PairHash> local_map;
        std::unordered_map<std::pair<int, int>, int, PairHash> local_delta;
    };

    auto worker_loop = [&](Worker* w) {
        while (true) {
            std::unique_lock<std::mutex> lock(w->mtx);
            w->cv.wait(lock, [w]() { return !w->done; });

            if (w->command == 3) {
                break;
            } else if (w->command == 1) {
                w->local_map.clear();
                for (size_t w_idx = w->start; w_idx < w->end; ++w_idx) {
                    const auto& word = words[w_idx];
                    if (word.ids.size() < 2) continue;
                    for (size_t idx = 0; idx + 1 < word.ids.size(); ++idx) {
                        w->local_map[{word.ids[idx], word.ids[idx + 1]}] += word.count;
                    }
                }
            } else if (w->command == 2) {
                w->local_delta.clear();
                for (size_t w_idx = w->start; w_idx < w->end; ++w_idx) {
                    auto& word = words[w_idx];
                    if (word.ids.size() < 2) continue;

                    bool has_pair = false;
                    for (size_t idx = 0; idx + 1 < word.ids.size(); ++idx) {
                        if (word.ids[idx] == best_pair.first && word.ids[idx + 1] == best_pair.second) {
                            has_pair = true;
                            break;
                        }
                    }
                    if (!has_pair) continue;

                    for (size_t idx = 0; idx + 1 < word.ids.size(); ++idx) {
                        w->local_delta[{word.ids[idx], word.ids[idx + 1]}] -= word.count;
                    }

                    size_t write_idx = 0;
                    for (size_t idx = 0; idx < word.ids.size(); ) {
                        if (idx + 1 < word.ids.size() && word.ids[idx] == best_pair.first && word.ids[idx + 1] == best_pair.second) {
                            word.ids[write_idx++] = new_id;
                            idx += 2;
                        } else {
                            word.ids[write_idx++] = word.ids[idx];
                            idx += 1;
                        }
                    }
                    word.ids.resize(write_idx);

                    if (word.ids.size() >= 2) {
                        for (size_t idx = 0; idx + 1 < word.ids.size(); ++idx) {
                            w->local_delta[{word.ids[idx], word.ids[idx + 1]}] += word.count;
                        }
                    }
                }
            }

            w->done = true;
            lock.unlock();
            w->cv.notify_one();
        }
    };

    std::vector<std::unique_ptr<Worker>> worker_pool;
    if (num_threads > 1) {
        size_t chunk_size = (words.size() + num_threads - 1) / num_threads;
        for (int t = 0; t < num_threads; ++t) {
            auto w = std::make_unique<Worker>();
            w->start = t * chunk_size;
            w->end = std::min(w->start + chunk_size, words.size());
            w->done = true;
            w->command = 0;
            worker_pool.push_back(std::move(w));
        }

        for (int t = 0; t < num_threads; ++t) {
            worker_pool[t]->t = std::thread(worker_loop, worker_pool[t].get());
        }
    }

    auto trigger_command = [&](int cmd) {
        for (int t = 0; t < num_threads; ++t) {
            std::lock_guard<std::mutex> lock(worker_pool[t]->mtx);
            worker_pool[t]->command = cmd;
            worker_pool[t]->done = false;
            worker_pool[t]->cv.notify_one();
        }
    };

    auto wait_for_workers = [&]() {
        for (int t = 0; t < num_threads; ++t) {
            std::unique_lock<std::mutex> lock(worker_pool[t]->mtx);
            worker_pool[t]->cv.wait(lock, [&]() { return worker_pool[t]->done; });
        }
    };

    std::unordered_map<std::pair<int, int>, int, PairHash> pair_counts;

    if (num_threads > 1) {
        trigger_command(1);
        wait_for_workers();

        for (int t = 0; t < num_threads; ++t) {
            for (const auto& kv : worker_pool[t]->local_map) {
                pair_counts[kv.first] += kv.second;
            }
        }
    } else {
        for (const auto& w : words) {
            if (w.ids.size() < 2) continue;
            for (size_t idx = 0; idx + 1 < w.ids.size(); ++idx) {
                pair_counts[{w.ids[idx], w.ids[idx + 1]}] += w.count;
            }
        }
    }

    while (current_vocab_size < target_vocab_size) {
        if (pair_counts.empty()) {
            break;
        }

        best_pair = {-1, -1};
        int max_count = -1;
        for (const auto& kv : pair_counts) {
            if (kv.second > max_count) {
                max_count = kv.second;
                best_pair = kv.first;
            } else if (kv.second == max_count) {
                if (kv.first < best_pair) {
                    best_pair = kv.first;
                }
            }
        }

        if (max_count <= 0) {
            break;
        }

        new_id = current_vocab_size;
        merge_rules[best_pair] = new_id;
        merges.push_back(best_pair);
        vocab_decoding[new_id] = vocab_decoding[best_pair.first] + vocab_decoding[best_pair.second];

        if (num_threads > 1) {
            trigger_command(2);
            wait_for_workers();

            for (int t = 0; t < num_threads; ++t) {
                for (const auto& kv : worker_pool[t]->local_delta) {
                    pair_counts[kv.first] += kv.second;
                    if (pair_counts[kv.first] <= 0) {
                        pair_counts.erase(kv.first);
                    }
                }
            }
        } else {
            for (auto& word : words) {
                if (word.ids.size() < 2) continue;
                bool has_pair = false;
                for (size_t idx = 0; idx + 1 < word.ids.size(); ++idx) {
                    if (word.ids[idx] == best_pair.first && word.ids[idx + 1] == best_pair.second) {
                        has_pair = true;
                        break;
                    }
                }
                if (!has_pair) continue;

                for (size_t idx = 0; idx + 1 < word.ids.size(); ++idx) {
                    auto pair = std::make_pair(word.ids[idx], word.ids[idx + 1]);
                    pair_counts[pair] -= word.count;
                    if (pair_counts[pair] <= 0) {
                        pair_counts.erase(pair);
                    }
                }

                size_t write_idx = 0;
                for (size_t idx = 0; idx < word.ids.size(); ) {
                    if (idx + 1 < word.ids.size() && word.ids[idx] == best_pair.first && word.ids[idx + 1] == best_pair.second) {
                        word.ids[write_idx++] = new_id;
                        idx += 2;
                    } else {
                        word.ids[write_idx++] = word.ids[idx];
                        idx += 1;
                    }
                }
                word.ids.resize(write_idx);

                if (word.ids.size() >= 2) {
                    for (size_t idx = 0; idx + 1 < word.ids.size(); ++idx) {
                        auto pair = std::make_pair(word.ids[idx], word.ids[idx + 1]);
                        pair_counts[pair] += word.count;
                    }
                }
            }
        }

        current_vocab_size++;
    }

    if (num_threads > 1) {
        trigger_command(3);
        for (int t = 0; t < num_threads; ++t) {
            if (worker_pool[t]->t.joinable()) {
                worker_pool[t]->t.join();
            }
        }
    }

    m_vocab_size = current_vocab_size;
    build_trie();
}

int BPETokenizer::get_vocab_size() const {
    return m_vocab_size;
}

std::string BPETokenizer::get_token_string(int id) const {
    auto it = vocab_decoding.find(id);
    if (it != vocab_decoding.end()) {
        return it->second;
    }
    auto it_spec = special_decoding.find(id);
    if (it_spec != special_decoding.end()) {
        return it_spec->second;
    }
    if (id >= 0 && id < 256) {
        return std::string(1, static_cast<char>(id));
    }
    return "";
}

void BPETokenizer::add_special_token(const std::string& token) {
    if (token.empty() || special_tokens.find(token) != special_tokens.end()) {
        return;
    }
    int new_id = m_vocab_size;
    special_tokens[token] = new_id;
    special_decoding[new_id] = token;
    m_vocab_size++;
    trie.insert(token, new_id);
}
