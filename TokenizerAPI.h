#pragma once

#ifdef TOKENIZER_EXPORTS
#define TOKENIZER_API __declspec(dllexport)
#else
#define TOKENIZER_API __declspec(dllimport)
#endif
