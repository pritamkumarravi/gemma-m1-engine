#pragma once
#include "gemma.h"
#include "tokenizer.h"

// The same conversation in a browser: a small web server for this Mac only, until Ctrl-C. It speaks the part of
// llama.cpp's server language that llama.cpp's chat page needs. `page` is the folder with that page (get_page.sh).
int serve(Gemma & model, const Tokenizer & tokenizer, int context, bool maths, double hold, const std::string & page, int port);
