#include "gpu.h"
#import <Metal/Metal.h>
#include <cstdio>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>

namespace gpu {

static void need(bool ok, const char * what, NSError * error = nil) {
    if (ok) return;
    fprintf(stderr, "gpu: %s%s%s\n", what, error ? ": " : "", error ? error.localizedDescription.UTF8String : "");
    exit(1);
}

static id<MTLDevice> device() {
    static id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    need(d != nil, "no Metal device");
    return d;
}

static id<MTLCommandQueue> queue() {
    static id<MTLCommandQueue> q = [device() newCommandQueue];
    return q;
}

// Objective-C counts references. Handing an object to C++ keeps one count, so it stays alive.
static void * keep(id object) { return (void *) CFBridgingRetain(object); }
template <typename T> static T as(void * p) { return (__bridge T) p; }

static std::vector<id<MTLBuffer>> & buffers() { static auto & all = *new std::vector<id<MTLBuffer>>; return all; }

void hold(double seconds) {
    using Clock = std::chrono::steady_clock;
    struct Holder {
        std::mutex lock;
        std::condition_variable changed;
        Clock::time_point until;
    };
    static Holder & h = *new Holder;             // never destroyed: the thread below runs until the program ends
    static std::once_flag once;
    {
        std::lock_guard l(h.lock);
        h.until = Clock::now() + std::chrono::milliseconds(long(seconds * 1000));
    }
    if (@available(macOS 15, *)) std::call_once(once, [] {
        id<MTLResidencySet> set = [device() newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
        if (!set) return;                        // only slower without it
        for (id<MTLBuffer> b : buffers()) [set addAllocation:b];
        [set commit];
        std::thread([set] {
            std::unique_lock l(h.lock);
            while (true) {
                h.changed.wait(l, [] { return Clock::now() < h.until; });
                while (Clock::now() < h.until) {             // one request is not enough: macOS forgets it after a few seconds
                    l.unlock();
                    @autoreleasepool { [set requestResidency]; }
                    l.lock();
                    h.changed.wait_until(l, std::min(h.until, Clock::now() + std::chrono::milliseconds(500)));
                }
                [set endResidency];
            }
        }).detach();
    });
    h.changed.notify_one();
}

static Buffer made(id<MTLBuffer> b, size_t size) {
    need(b != nil, "cannot create a buffer");
    buffers().push_back(b);
    return {keep(b), (char *) b.contents, size};
}

Buffer alloc(size_t size) {
    return made([device() newBufferWithLength:size options:MTLResourceStorageModeShared], size);
}

Buffer wrap(void * data, size_t size) {
    return made([device() newBufferWithBytesNoCopy:data length:size options:MTLResourceStorageModeShared deallocator:nil], size);
}

Library compile(const std::string & source, const std::map<std::string, int> & macros) {
    @autoreleasepool {
        NSMutableDictionary * m = [NSMutableDictionary dictionary];
        for (auto & [name, value] : macros) m[@(name.c_str())] = @(value);
        MTLCompileOptions * options = [MTLCompileOptions new];
        options.preprocessorMacros = m;
        NSError * error = nil;
        id<MTLLibrary> library = [device() newLibraryWithSource:@(source.c_str()) options:options error:&error];
        need(library != nil, "cannot compile", error);
        return {keep(library)};
    }
}

Kernel kernel(Library library, const std::string & name, const std::vector<Constant> & constants) {
    @autoreleasepool {
        MTLFunctionConstantValues * values = [MTLFunctionConstantValues new];
        for (auto & c : constants) {
            const short s = c.value; const int i = c.value; const bool b = c.value;
            if (c.type == Constant::Short) [values setConstantValue:&s type:MTLDataTypeShort atIndex:c.index];
            if (c.type == Constant::Int)   [values setConstantValue:&i type:MTLDataTypeInt   atIndex:c.index];
            if (c.type == Constant::Bool)  [values setConstantValue:&b type:MTLDataTypeBool  atIndex:c.index];
        }
        NSError * error = nil;
        id<MTLFunction> f = [as<id<MTLLibrary>>(library.id) newFunctionWithName:@(name.c_str()) constantValues:values error:&error];
        need(f != nil, name.c_str(), error);
        id<MTLComputePipelineState> p = [device() newComputePipelineStateWithFunction:f error:&error];
        need(p != nil, name.c_str(), error);
        return {keep(p), (int) p.maxTotalThreadsPerThreadgroup, (int) p.threadExecutionWidth};
    }
}

Pass::Pass(bool overlap) {
    @autoreleasepool {
        id<MTLCommandBuffer> c = [queue() commandBuffer];
        commands = keep(c);
        encoder = keep([c computeCommandEncoderWithDispatchType:overlap ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial]);
    }
}

Pass::~Pass() {
    if (encoder) { [as<id<MTLComputeCommandEncoder>>(encoder) endEncoding]; CFRelease(encoder); }   // never run
    CFRelease(commands);
}

void Pass::use(const Kernel & k) {
    [as<id<MTLComputeCommandEncoder>>(encoder) setComputePipelineState:as<id<MTLComputePipelineState>>(k.id)];
}
void Pass::bytes(int index, const void * data, size_t size) {
    [as<id<MTLComputeCommandEncoder>>(encoder) setBytes:data length:size atIndex:index];
}
void Pass::buffer(int index, const Buffer & b, size_t offset) {
    [as<id<MTLComputeCommandEncoder>>(encoder) setBuffer:as<id<MTLBuffer>>(b.id) offset:offset atIndex:index];
}
void Pass::scratch(int index, size_t size) {
    [as<id<MTLComputeCommandEncoder>>(encoder) setThreadgroupMemoryLength:size atIndex:index];
}
void Pass::dispatch(size_t groups, size_t width, size_t height) {
    [as<id<MTLComputeCommandEncoder>>(encoder) dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                                              threadsPerThreadgroup:MTLSizeMake(width, height, 1)];
}

void Pass::wait() {
    [as<id<MTLComputeCommandEncoder>>(encoder) memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void Pass::start() {
    @autoreleasepool {
        need(encoder != nullptr, "a pass runs once");
        [as<id<MTLComputeCommandEncoder>>(encoder) endEncoding];
        CFRelease(encoder);
        encoder = nullptr;
        [as<id<MTLCommandBuffer>>(commands) commit];
    }
}

double Pass::finish() {
    @autoreleasepool {
        need(encoder == nullptr, "a pass must start before it can finish");
        id<MTLCommandBuffer> c = as<id<MTLCommandBuffer>>(commands);
        [c waitUntilCompleted];
        need(c.error == nil, "a pass failed", c.error);
        return (c.GPUEndTime - c.GPUStartTime) * 1000;
    }
}

}
