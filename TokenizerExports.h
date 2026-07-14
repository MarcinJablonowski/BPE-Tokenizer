#pragma once

#ifdef TOKENIZER_EXPORTS
#define TOKENIZER_API __declspec(dllexport)
#else
#define TOKENIZER_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

TOKENIZER_API void* create_tokenizer();
TOKENIZER_API void destroy_tokenizer(void* handle);

TOKENIZER_API void tokenizer_train(void* handle, const char* text, int target_vocab_size);
TOKENIZER_API void tokenizer_add_special_token(void* handle, const char* token);
TOKENIZER_API int tokenizer_encode(void* handle, const char* text, int* out_tokens, int max_len);
TOKENIZER_API void tokenizer_decode(void* handle, const int* tokens, int len, char* out_text, int max_len);

TOKENIZER_API int tokenizer_get_vocab_size(void* handle);
TOKENIZER_API void tokenizer_get_token_string(void* handle, int id, char* out_text, int max_len);

#ifdef __cplusplus
}
#endif
