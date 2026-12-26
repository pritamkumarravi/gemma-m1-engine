#include "gguf.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

[[noreturn]] void stop(const std::string & why) {
    fprintf(stderr, "gguf: %s\n", why.c_str());
    exit(1);
}

struct Reader {
    const char * p, * end;

    void need(size_t n) const { if (n > size_t(end - p)) stop("file ends too early"); }
    template <typename T> T get() {
        need(sizeof(T));
        T v;
        memcpy(&v, p, sizeof v);                 // values are not aligned in the file
        p += sizeof v;
        return v;
    }
    std::string text() {
        const auto n = get<uint64_t>();
        need(n);
        std::string s(p, n);
        p += n;
        return s;
    }
    double number(uint32_t type) {
        switch (type) {
            case 0:  return get<uint8_t>();
            case 1:  return get<int8_t>();
            case 2:  return get<uint16_t>();
            case 3:  return get<int16_t>();
            case 4:  return get<uint32_t>();
            case 5:  return get<int32_t>();
            case 6:  return get<float>();
            case 7:  return get<uint8_t>() != 0;
            case 10: return double(get<uint64_t>());
            case 11: return double(get<int64_t>());
            case 12: return get<double>();
        }
        stop("unknown value type " + std::to_string(type));
    }
    GGUF::Value value() {
        const auto type = get<uint32_t>();
        if (type == 8) return text();
        if (type != 9) return number(type);
        const auto item = get<uint32_t>();
        const auto n = get<uint64_t>();
        need(n);                                 // every item takes at least a byte
        if (item == 8) {
            std::vector<std::string> v;
            for (uint64_t i = 0; i < n; ++i) v.push_back(text());
            return v;
        }
        std::vector<double> v;
        for (uint64_t i = 0; i < n; ++i) v.push_back(number(item));
        return v;
    }
};

}

GGUF::GGUF(const std::string & path) {
    const int fd = open(path.c_str(), O_RDONLY);
    struct stat info;
    if (fd < 0 || fstat(fd, &info) != 0) stop("cannot open " + path);
    size = info.st_size;
    void * m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);                                   // the mapping stays valid
    if (m == MAP_FAILED) stop("cannot map " + path);
    data = static_cast<char *>(m);

    Reader r{data, data + size};
    if (r.get<uint32_t>() != 0x46554747) stop("not a GGUF file");      // "GGUF"
    if (const auto v = r.get<uint32_t>(); v != 3) stop("version " + std::to_string(v) + " is not supported");
    const auto n_tensors = r.get<uint64_t>(), n_meta = r.get<uint64_t>();
    for (uint64_t i = 0; i < n_meta; ++i) {
        auto key = r.text();
        meta[key] = r.value();
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        Tensor t;
        t.name = r.text();
        t.shape.resize(r.get<uint32_t>());
        size_t count = 1;
        for (auto & n : t.shape) count *= n = r.get<uint64_t>();
        t.type = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        switch (t.type) {
            case 0: t.bytes = count * 4; break;
            case 1: t.bytes = count * 2; break;
            case 2: t.bytes = count / 32 * 18; break;                  // 32 weights: a 2-byte scale and 16 bytes
            default: stop(t.name + " has unsupported type " + std::to_string(t.type));
        }
        if (t.shape.empty()) stop(t.name + " has no shape");
        tensors.push_back(t);
    }
    // weights start at the next aligned position, and offsets count from there
    const auto a = meta.find("general.alignment");
    const size_t align = a == meta.end() ? 32 : size_t(std::get<double>(a->second));
    const size_t start = (size_t(r.p - data) + align - 1) / align * align;
    for (auto & t : tensors) {
        t.offset += start;
        if (t.offset > size || t.bytes > size - t.offset) stop(t.name + " runs past the end of the file");
    }
}
