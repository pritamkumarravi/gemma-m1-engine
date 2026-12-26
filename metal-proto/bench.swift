// Times Q4_0 matrix x R-vector kernels over every matrix Gemma reads per token.
//   bench ops.json REPS VARIANT...            GPU time of a whole pass, variants interleaved
//   bench ops.json check OUTDIR VARIANT...    writes inputs and outputs of the check tensors
// VARIANT:  llama:R            llama.cpp's own choice for R rows
//           llama:R:NT:NSG     its 8x8 tile kernel, NT tiles high, NSG SIMD groups, for every matrix
//           NAME:R:NR0:NSG     kernel NAME from kernels.metal
import Foundation
import Metal

struct Op: Decodable { let name: String; let offset, rows, cols, bytes: Int; let check: Bool }
struct Model: Decodable { let path: String; let ops: [Op] }
struct Args { var rows, cols: UInt32 }

let argv = CommandLine.arguments
let here = URL(fileURLWithPath: argv[0]).deletingLastPathComponent()
let model = try JSONDecoder().decode(Model.self, from: Data(contentsOf: URL(fileURLWithPath: argv[1])))
let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let page = Int(getpagesize())

// Map the file without copying. Ranges split around the per-layer table, so it is never wired.
let fd = open(model.path, O_RDONLY)
precondition(fd >= 0, "cannot open model")
struct Range { var lo, hi: Int; var buffer: MTLBuffer! = nil }
var ranges: [Range] = []
for op in model.ops.sorted(by: { $0.offset < $1.offset }) {
    let hi = op.offset + op.bytes
    if let l = ranges.last, op.offset - l.hi < 100_000_000 { ranges[ranges.count - 1].hi = hi }
    else { ranges.append(Range(lo: op.offset / page * page, hi: hi)) }
}
for i in ranges.indices {
    let n = (ranges[i].hi - ranges[i].lo + page - 1) / page * page
    let p = mmap(nil, n, PROT_READ, MAP_SHARED, fd, off_t(ranges[i].lo))!
    precondition(p != MAP_FAILED)
    guard let b = device.makeBuffer(bytesNoCopy: p, length: n, options: .storageModeShared, deallocator: nil)
    else { fatalError("no buffer of \(n) bytes; device limit \(device.maxBufferLength)") }
    ranges[i].buffer = b
}
func weights(_ op: Op) -> (MTLBuffer, Int) {
    let r = ranges.first { $0.lo <= op.offset && op.offset + op.bytes <= $0.hi }!
    return (r.buffer, op.offset - r.lo)
}

let maxCols = model.ops.map(\.cols).max()!, maxRows = model.ops.map(\.rows).max()!
let x = device.makeBuffer(length: 8 * maxCols * 4)!, out = device.makeBuffer(length: 8 * maxRows * 4 + 65536)!
let xp = x.contents().bindMemory(to: Float.self, capacity: 8 * maxCols)
srand48(1); for i in 0..<8 * maxCols { xp[i] = Float(drand48() * 2 - 1) }

func inlined(_ files: [String]) throws -> String {           // resolve the few local #includes by hand
    let dir = here.appendingPathComponent("third_party/llama.cpp"); var seen = Set<String>()
    func load(_ f: String) throws -> String {
        if !seen.insert(f).inserted { return "" }
        return try String(contentsOf: dir.appendingPathComponent(f), encoding: .utf8).split(separator: "\n", omittingEmptySubsequences: false)
            .map { l in
                let t = l.trimmingCharacters(in: .whitespaces)
                if t == "#pragma once" { return "" }
                if t.hasPrefix("#include \"") { return try load(String(t.split(separator: "\"")[1])) }
                return String(l)
            }.joined(separator: "\n")
    }
    return try files.map(load).joined(separator: "\n")
}
var llamaLib: MTLLibrary?
func pipeline(_ lib: MTLLibrary, _ name: String, _ fc: MTLFunctionConstantValues? = nil) throws -> MTLComputePipelineState {
    try device.makeComputePipelineState(function: fc == nil ? lib.makeFunction(name: name)! : lib.makeFunction(name: name, constantValues: fc!))
}
// ggml_metal_kargs_mul_mv and _ext differ only near the end
func kargs(_ op: Op, _ R: Int, nr0: Int?) -> [UInt8] {
    var d = [UInt8]()
    func i32(_ v: Int) { withUnsafeBytes(of: Int32(v)) { d += $0 } }
    func i16(_ v: Int) { withUnsafeBytes(of: Int16(v)) { d += $0 } }
    func u64(_ v: Int) { while d.count % 8 != 0 { d.append(0) }; withUnsafeBytes(of: UInt64(v)) { d += $0 } }
    let nb1 = op.cols / 32 * 18
    i32(op.cols); i32(op.rows); i32(1); u64(18); u64(nb1); u64(op.bytes); u64(op.bytes)
    i32(op.cols); i32(R); i32(1); u64(4); u64(op.cols * 4); u64(op.cols * 4 * R); u64(op.cols * 4 * R)
    i32(op.rows); i32(R); if let n = nr0 { i32(n) }; i16(1); i16(1)
    while d.count % 8 != 0 { d.append(0) }
    return d
}

final class Variant {
    let name: String, R: Int
    var encode: ((MTLComputeCommandEncoder, Op) -> Void)!
    var times: [Double] = []
    var threads = 0                                          // Metal lowers this when a kernel needs many registers
    init(_ s: String) throws {
        name = s
        let p = s.split(separator: ":").map(String.init)
        R = Int(p[1])!
        if p[0] == "llama" { try llama(p.count > 2 ? (Int(p[2])!, Int(p[3])!) : nil) } else { try mine(p[0], Int(p[2])!, Int(p[3])!) }
    }
    func bind(_ e: MTLComputeCommandEncoder, _ op: Op) {
        let (b, o) = weights(op)
        e.setBuffer(b, offset: o, index: 1); e.setBuffer(x, offset: 0, index: 2); e.setBuffer(out, offset: 0, index: 3)
    }
    func mine(_ fn: String, _ nr0: Int, _ nsg: Int) throws {
        let o = MTLCompileOptions()
        o.preprocessorMacros = ["R": R as NSNumber, "NR0": nr0 as NSNumber, "NSG": nsg as NSNumber]
        let src = try String(contentsOf: here.appendingPathComponent("kernels.metal"), encoding: .utf8)
        let pso = try pipeline(device.makeLibrary(source: src, options: o), fn)
        precondition(pso.maxTotalThreadsPerThreadgroup >= 32 * nsg && pso.threadExecutionWidth == 32, "\(name): threadgroup too large")
        threads = pso.maxTotalThreadsPerThreadgroup
        encode = { [unowned self] e, op in
            precondition(op.rows % (nr0 * nsg) == 0, "\(op.name) rows")
            var a = Args(rows: UInt32(op.rows), cols: UInt32(op.cols))
            e.setComputePipelineState(pso); e.setBytes(&a, length: 8, index: 0); bind(e, op)
            e.dispatchThreadgroups(MTLSize(width: op.rows / (nr0 * nsg), height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 32 * nsg, height: 1, depth: 1))
        }
    }
    func llama(_ shape: (nt: Int, nsg: Int)?) throws {
        if llamaLib == nil { llamaLib = try device.makeLibrary(source: inlined(["mul_mv.metal", "mul_mv_mma.metal"]), options: nil) }
        func constants(_ base: Int, _ shorts: [Int]) -> MTLFunctionConstantValues {
            let c = MTLFunctionConstantValues()
            for (i, v) in shorts.enumerated() { var s = Int16(v); c.setConstantValue(&s, type: .short, index: base + i) }
            return c
        }
        if R == 1 && shape == nil {                                          // ggml_metal_op_mul_mat_mv: 4 rows, 2 SIMD groups
            let c = constants(600, [2, 1, 1, 1, 1]); var f = false; c.setConstantValue(&f, type: .bool, index: 605)
            let pso = try pipeline(llamaLib!, "kernel_mul_mv_q4_0_f32", c)
            encode = { [unowned self] e, op in
                let a = kargs(op, 1, nr0: 4)
                e.setComputePipelineState(pso); e.setBytes(a, length: a.count, index: 0); bind(e, op)
                e.setThreadgroupMemoryLength(16, index: 0)
                e.dispatchThreadgroups(MTLSize(width: (op.rows + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 2, depth: 1))
            }
            return
        }
        var cache: [String: MTLComputePipelineState] = [:]   // ggml_metal_op_mul_mat_mma and its tiling rule
        encode = { [unowned self] e, op in
            func halve(_ n: Int, _ limit: Int) -> Int { var n = n; while n > 1 && n > limit { n /= 2 }; return n }
            var nsg = halve(op.rows <= 64 ? 32 : op.rows <= 6144 ? 16 : 8, op.cols / 32)
            var nt = halve(4, min(16384 / (nsg * 256), op.rows / 1024))
            if let s = shape { nsg = min(s.nsg, op.cols / 32); nt = s.nt }
            func pso(_ nsg: Int) -> MTLComputePipelineState {
                let key = "\(nt) \(nsg) \(op.cols)"
                if let p = cache[key] { return p }
                let c = constants(2300, [nsg, 1, 1, 1]); var n = Int32(op.cols), f = false
                c.setConstantValue(&n, type: .int, index: 2304); c.setConstantValue(&f, type: .bool, index: 2305)
                cache[key] = try! pipeline(llamaLib!, "kernel_mul_mv_mma_q4_0_f32_nt\(nt)_rt1", c)
                return cache[key]!
            }
            while nsg > 1 && pso(nsg).maxTotalThreadsPerThreadgroup < nsg * 32 { nsg /= 2 }
            let a = kargs(op, R, nr0: nil)
            e.setComputePipelineState(pso(nsg)); e.setBytes(a, length: a.count, index: 0); bind(e, op)
            e.setBuffer(out, offset: 0, index: 4)
            e.setThreadgroupMemoryLength(nsg * nt * 256, index: 0)
            e.dispatchThreadgroups(MTLSize(width: (op.rows + 8 * nt - 1) / (8 * nt), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: nsg, depth: 1))
        }
    }
    func run(_ ops: [Op]) -> Double {                        // GPU milliseconds; dispatches run one after another
        let c = queue.makeCommandBuffer()!, e = c.makeComputeCommandEncoder()!
        for op in ops { encode(e, op) }
        e.endEncoding(); c.commit(); c.waitUntilCompleted()
        if let err = c.error { fatalError("\(name): \(err)") }
        return (c.gpuEndTime - c.gpuStartTime) * 1000
    }
}

if argv[2] == "check" {
    let dir = URL(fileURLWithPath: argv[3])
    try Data(bytes: x.contents(), count: x.length).write(to: dir.appendingPathComponent("x.bin"))
    for s in argv[4...] {
        let v = try Variant(s)
        for op in model.ops where op.check {
            _ = v.run([op])
            try Data(bytes: out.contents(), count: v.R * op.rows * 4).write(to: dir.appendingPathComponent("\(s)|\(op.name).bin"))
        }
    }
} else {
    let vs = try argv[3...].map(Variant.init), gb = Double(model.ops.map(\.bytes).reduce(0, +)) / 1e9
    for v in vs { _ = v.run(model.ops) }                     // warm-up: page in the file, compile pipelines
    for _ in 0..<Int(argv[2])! { for v in vs { v.times.append(v.run(model.ops)) } }
    print("variant             best ms  median ms   GB/s  max threads")
    for v in vs {
        let t = v.times.sorted()
        print(v.name.padding(toLength: 18, withPad: " ", startingAt: 0), String(format: "%8.1f %10.1f %6.1f", t[0], t[t.count / 2], gb / t[t.count / 2] * 1000), v.threads == 0 ? "" : String(format: "%8d", v.threads))
    }
}
