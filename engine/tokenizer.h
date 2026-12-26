// Text to token numbers. (Gemma::text goes the other way.)
#pragma once
#include "gguf.h"
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

class Tokenizer {
public:
    explicit Tokenizer(const GGUF & file);       // keeps references into `file`

    // With `special`, names such as <|turn> become the tokens they name. Leave it off for text from
    // a user, so that nobody can forge the end of a turn by typing it.
    std::vector<int> encode(const std::string & text, bool special = false) const;
    int id(const std::string & token) const;     // stops the program if there is no such token

private:
    void encode_line(const std::string & line, std::vector<int> & out) const;

    std::unordered_map<std::string_view, int> ids, ranks;         // `ranks`: "left right" -> which merge comes first
    std::vector<std::string_view> specials;      // longest first
};
