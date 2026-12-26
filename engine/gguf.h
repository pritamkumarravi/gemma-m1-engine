// Reads a GGUF file: a header, key/value metadata, a tensor table, then the weights.
// The file is mapped, not loaded: the system brings in each page when it is first touched.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

struct Tensor {
    std::string name;
    uint32_t type;                       // 0 = F32, 1 = F16, 2 = Q4_0
    std::vector<uint64_t> shape;         // file order: shape[0] is the row length
    size_t offset, bytes;                // position in the file, and size there
    size_t cols() const { return shape[0]; }
    size_t rows() const { return shape.size() > 1 ? shape[1] : 1; }
};

struct GGUF {
    using Value = std::variant<double, std::string, std::vector<double>, std::vector<std::string>>;

    explicit GGUF(const std::string & path);     // stops the program if the file is not usable
    std::map<std::string, Value> meta;           // every number and boolean is kept as a double
    std::vector<Tensor> tensors;
    char * data = nullptr;                       // start of the mapped file
    size_t size = 0;
};
