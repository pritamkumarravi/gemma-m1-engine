#pragma once
#include "gemma.h"
#include "tokenizer.h"

// A conversation in the terminal, until /exit. `maths` turns on thinking.
int chat(Gemma & model, const Tokenizer & tokenizer, int context, bool maths);

// How many bytes of `s` are complete characters: the last one may still miss some.
size_t whole_characters(const std::string & s);
