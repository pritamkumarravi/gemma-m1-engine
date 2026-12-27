#pragma once
#include "gemma.h"
#include "tokenizer.h"

// A conversation in the terminal, until /exit. `maths` turns on thinking.
// Between answers the model stays in memory for `hold` seconds.
int chat(Gemma & model, const Tokenizer & tokenizer, int context, bool maths, double hold);

// How many bytes of `s` are complete characters: the last one may still miss some.
size_t whole_characters(const std::string & s);
