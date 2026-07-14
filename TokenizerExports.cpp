#include "TokenizerExports.h"
#include "BPETokenizer.h"
#include <algorithm>
#include <vector>
#include <string>

void* create_tokenizer() {
    return new BPETokenizer();
}

void destroy_tokenizer(void* handle) {
    delete static_cast<BPETokenizer*>(handle);
}

void tokenizer_train(void* handle, const char* text, int target_vocab_size) {
    if (!handle || !text) return;
    static_cast<BPETokenizer*>(handle)->train(text, target_vocab_size);
}

void tokenizer_add_special_token(void* handle, const char* token) {
    if (!handle || !token) return;
    static_cast<BPETokenizer*>(handle)->add_special_token(token);
}

int tokenizer_encode(void* handle, const char* text, int* out_tokens, int max_len) {
    if (!handle || !text || !out_tokens || max_len <= 0) return 0;
    auto tokens = static_cast<BPETokenizer*>(handle)->encode(text);
    int copy_len = std::min(static_cast<int>(tokens.size()), max_len);
    for (int i = 0; i < copy_len; ++i) {
        out_tokens[i] = tokens[i];
    }
    return static_cast<int>(tokens.size());
}

void tokenizer_decode(void* handle, const int* tokens, int len, char* out_text, int max_len) {
    if (!handle || !tokens || len <= 0 || !out_text || max_len <= 0) {
        if (out_text && max_len > 0) out_text[0] = '\0';
        return;
    }
    std::vector<int> token_vec(tokens, tokens + len);
    std::string text = static_cast<BPETokenizer*>(handle)->decode(token_vec);
    int copy_len = std::min(static_cast<int>(text.size()), max_len - 1);
    for (int i = 0; i < copy_len; ++i) {
        out_text[i] = text[i];
    }
    out_text[copy_len] = '\0';
}

int tokenizer_get_vocab_size(void* handle) {
    if (!handle) return 0;
    return static_cast<BPETokenizer*>(handle)->get_vocab_size();
}

void tokenizer_get_token_string(void* handle, int id, char* out_text, int max_len) {
    if (!handle || !out_text || max_len <= 0) {
        if (out_text && max_len > 0) out_text[0] = '\0';
        return;
    }
    std::string text = static_cast<BPETokenizer*>(handle)->get_token_string(id);
    int copy_len = std::min(static_cast<int>(text.size()), max_len - 1);
    for (int i = 0; i < copy_len; ++i) {
        out_text[i] = text[i];
    }
    out_text[copy_len] = '\0';
}
