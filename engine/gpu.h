// The few things we need from Metal, as plain C++. gpu.mm is the only file that talks to Apple's API.
// Kernels, libraries and buffers live until the program ends.
#pragma once
#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace gpu {

struct Buffer { void * id = nullptr; char * data = nullptr; size_t size = 0; };   // CPU and GPU see the same memory
struct Library { void * id = nullptr; };
struct Kernel { void * id = nullptr; int max_threads = 0, simd_width = 0; };
struct Constant { int index; enum Type { Short, Int, Bool } type; int value; };   // fixed when the kernel is compiled

Buffer alloc(size_t size);
Buffer wrap(void * data, size_t size);              // no copy; both must be multiples of the page size

// Keep all buffers in memory for this long from now; a new call replaces the time left, and 0 lets go. Otherwise macOS
// takes the memory of an idle GPU back within seconds, and the next pass waits while the weights are read from disk again.
void hold(double seconds);

Library compile(const std::string & source, const std::map<std::string, int> & macros = {});
Kernel kernel(Library library, const std::string & name, const std::vector<Constant> & constants = {});

// A list of kernel runs, sent to the GPU together. They execute one after another, or, with `overlap`,
// at the same time except where wait() separates them.
class Pass {
public:
    explicit Pass(bool overlap = false);
    ~Pass();
    Pass(const Pass &) = delete;
    Pass & operator=(const Pass &) = delete;

    void use(const Kernel & k);
    void bytes(int index, const void * data, size_t size);             // small arguments, copied
    void buffer(int index, const Buffer & b, size_t offset = 0);
    void scratch(int index, size_t size);                              // memory shared by one threadgroup
    void dispatch(size_t groups, size_t width, size_t height = 1);     // threads per group: width x height
    void wait();                                                       // later kernels see the results of all earlier ones
    void start();                                                      // send it to the GPU and return at once
    double finish();                                                   // wait for it; returns GPU milliseconds
    double run() { start(); return finish(); }

private:
    void * commands, * encoder;
};

}
