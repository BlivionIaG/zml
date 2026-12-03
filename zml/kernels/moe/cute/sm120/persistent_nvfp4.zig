//! SM120 NVFP4 x NVFP4 grouped GEMM, hand-scheduled.
//!
//! The warp-MMA counterpart of `sm10x/persistent_nvfp4.zig`, with the same
//! operands: SM120 has no tensor memory, so the product is
//! `mma.sync ... kind::mxf4nvf4 ... m16n8k64` with accumulators in registers.
//!
//! One persistent CTA computes 128xN output tiles: 128 weight rows of one
//! expert (the MMA's M operand) against the N routed rows of one expert
//! group. Warp 8 streams K through a ring of stages of `stage_chunks` 64-wide
//! chunks: the packed weights through a 2D tensor map over their row-major
//! bytes, the activations (stored as MMA fragments, see `Plan`) and the 128x4
//! scale atoms as plain bulk copies. Warps
//! 0-7 each own 16 weight rows and N / 8 column groups, then run one of the
//! two epilogues through a shared-memory copy of the tile.
const std = @import("std");

const zml = @import("zml/core");
const cute = zml.kernel.cute;
const B = cute.Builder;
const V = cute.Value;
const nvfp4 = @import("../sm10x/nvfp4.zig");

const consumer_warps = 8;
const consumer_threads = consumer_warps * 32;
const threads = consumer_threads + 32;
/// Largest dynamic shared-memory allocation of an SM120 CTA.
const smem_capacity = 101376;
/// Values along K of one MMA.
pub const k_chunk = 64;
/// The stages follow the barriers.
const stage_base = 128;

const mma_ptx = "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 " ++
    "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13}, {$14}, {$16, $17}, {$15}, {$16, $17};";

/// What the consumer warps do with each finished 128xN accumulator tile.
pub const Epilogue = enum {
    /// Up projection: per-expert dequantization scale, the activation of the
    /// interleaved gate/up rows, then NVFP4 quantization (E4M3 scale per 16
    /// activations, scaled by the per-expert activation global scale) into
    /// the down GEMM's packed input and 128x4 scale layouts.
    act_nvfp4,
    /// Down projection: per-expert dequantization scale, then BF16 rows
    /// stored in route order `[routes, m]`, skipping padding rows.
    route_rows,
};

pub const Activation = enum {
    /// `silu(gate) * up`.
    swiglu,
    /// `gelu_tanh(gate) * up`.
    geglu_tanh,
};

pub const Config = struct {
    experts: i64,
    /// GEMM output rows (2 x intermediate for gate/up, hidden for down).
    m: i64,
    /// Tile N: rows in one routed expert group.
    n: i64 = 16,
    /// Reduction dimension, a multiple of `k_chunk`.
    k: i64,
    groups: i64,
    /// Resident CTAs: one per SM.
    persistent_ctas: i64 = 170,
    epilogue: Epilogue,
    /// Token/top-k routes; sizes the route-ordered output.
    routes: i64,
    activation: Activation = .swiglu,
    /// Ungrouped routing: group `g` is route `g` and holds one live row.
    direct: bool = false,

    pub fn routedRows(self: Config) i64 {
        return self.groups * self.n;
    }
};

/// Shared-memory plan: the full and empty barriers of every stage, the ring
/// of stages (A `[128][s * 32]`, SFA `[s][512]`, B `[s][n][32]`, SFB
/// `[s][512]`), then the epilogue's copy of the tile.
///
/// A warp's shared-memory load is only cheap when its 32 lanes read
/// neighbouring bytes, so B is stored as MMA fragments: the 32 bytes of a row
/// and chunk are the two words of lane 0, then of lanes 1 to 3, and a warp
/// reads 256 contiguous bytes per MMA. The activations have that layout in
/// global memory too, which makes a stage of B one contiguous copy.
const Plan = struct {
    m_tiles: i64,
    chunks: i64,
    /// Chunks per stage.
    s: i64,
    fills: i64,
    /// Chunks of the last stage of a tile.
    last: i64,
    stages: i64,
    stage_bytes: i64,
    sfa: i64,
    b: i64,
    sfb: i64,
    empty: i64,
    epi: i64,
    smem_bytes: i64,
    grid: i64,

    fn of(cfg: Config) Plan {
        std.debug.assert(@rem(cfg.m, 128) == 0 and @rem(cfg.k, k_chunk) == 0);
        const chunks = @divExact(cfg.k, k_chunk);
        // Measured on an RTX 5090: 128 K per stage for the widest tile, 256
        // below. The A box of a stage is one row segment per weight row
        // whatever its width, and three stages already saturate the ring.
        const s: i64 = @min(chunks, @as(i64, if (cfg.n <= 64) 4 else 2));
        const fills = @divTrunc(chunks + s - 1, s);
        const sfa = 128 * s * 32;
        const b = sfa + s * 512;
        const sfb = b + cfg.n * s * 32;
        const stage_bytes = sfb + s * 512;
        // BF16 `[n][64]` activations or BF16 `[n][128]` rows.
        const epi_bytes = cfg.n * @as(i64, if (cfg.epilogue == .act_nvfp4) 128 else 256);
        const stages = @min(@divTrunc(smem_capacity - stage_base - epi_bytes, stage_bytes), 8);
        std.debug.assert(stages >= 1);
        const epi = stage_base + stages * stage_bytes;
        const m_tiles = @divExact(cfg.m, 128);
        return .{
            .m_tiles = m_tiles,
            .chunks = chunks,
            .s = s,
            .fills = fills,
            .last = chunks - (fills - 1) * s,
            .stages = stages,
            .stage_bytes = stage_bytes,
            .sfa = sfa,
            .b = b,
            .sfb = sfb,
            .empty = 8 * stages,
            .epi = epi,
            .smem_bytes = epi + epi_bytes,
            .grid = @max(1, @min(cfg.groups * m_tiles, cfg.persistent_ctas)),
        };
    }
};

/// `schedule` is the routing schedule `[group experts | group sizes | active
/// group count]` (the route experts for direct routing); `alpha` the
/// per-expert FP32 dequantization scale of the GEMM output; `route_inverse`
/// maps each physical routed row to its token/top-k route.
const inputs = [_][:0]const u8{ "weight", "schedule", "input_quant", "weight_scale", "input_scale", "alpha", "route_inverse" };

/// `act_scale` is the per-expert global scale of the down GEMM's NVFP4 input.
const UpQuantized = cute.Program(Config, .{
    .name = "zml_nvfp4_sm120_up_act",
    .inputs = &(inputs ++ [_][:0]const u8{"act_scale"}),
    .outputs = &.{ "q", "s" },
    .run = buildProgram,
});

/// `routing_weights` are the `[routes]` FP32 weights of the output rows.
const DownRows = cute.Program(Config, .{
    .name = "zml_nvfp4_sm120_down_rows",
    .inputs = &(inputs ++ [_][:0]const u8{"routing_weights"}),
    .outputs = &.{"output"},
    .run = buildProgram,
});

pub const Inputs = struct {
    /// `[experts, m, k / 2]` packed FP4.
    weight: zml.Tensor,
    schedule: zml.Tensor,
    /// `[groups * n, k / 2]` packed FP4.
    input_quant: zml.Tensor,
    /// `[experts, m, k / 16]` E4M3 bytes in the 128x4 layout.
    weight_scale: zml.Tensor,
    /// `[groups, k / 16 * 128]` E4M3 bytes in the 128x4 layout.
    input_scale: zml.Tensor,
    /// `[experts]` FP32.
    alpha: zml.Tensor,
};

/// Up projection with the activation + NVFP4 epilogue: the routed packed FP4
/// rows `[groups * n, m / 4]` and their 128x4 E4M3 scales
/// `[groups, m / 32 * 128]`, ready for the down GEMM. `act_scale` is
/// `[experts]` FP32.
pub fn upQuantized(cfg: Config, a: Inputs, route_inverse: zml.Tensor, act_scale: zml.Tensor) struct { q: zml.Tensor, s: zml.Tensor } {
    std.debug.assert(cfg.epilogue == .act_nvfp4);
    const activations = @divExact(cfg.m, 2);
    const result = UpQuantized.call(.{
        .weight = a.weight,
        .schedule = a.schedule,
        .input_quant = a.input_quant,
        .weight_scale = a.weight_scale,
        .input_scale = a.input_scale,
        .alpha = a.alpha,
        .route_inverse = route_inverse,
        .act_scale = act_scale,
    }, .{
        .q = .init(.{ cfg.routedRows(), @divExact(activations, 2) }, .u8),
        .s = .init(.{ cfg.groups, @divExact(activations, 16) * 128 }, .u8),
    }, .{ .cfg = cfg });
    return .{ .q = result.q, .s = result.s };
}

/// Down projection storing BF16 `[routes, m]` in token/top-k order, each row
/// scaled by its `[routes]` FP32 routing weight.
pub fn downRows(cfg: Config, a: Inputs, route_inverse: zml.Tensor, routing_weights: zml.Tensor) zml.Tensor {
    std.debug.assert(cfg.epilogue == .route_rows);
    return DownRows.call(.{
        .weight = a.weight,
        .schedule = a.schedule,
        .input_quant = a.input_quant,
        .weight_scale = a.weight_scale,
        .input_scale = a.input_scale,
        .alpha = a.alpha,
        .route_inverse = route_inverse,
        .routing_weights = routing_weights,
    }, .{ .output = .init(.{ @max(cfg.routes, 1), cfg.m }, .bf16) }, .{ .cfg = cfg }).output;
}

pub const tile_widths = [_]i64{ 8, 16, 32, 64, 128 };

fn deviceName(epilogue: Epilogue) [:0]const u8 {
    return switch (epilogue) {
        .act_nvfp4 => "nvfp4_sm120_persistent_grouped_gemm_up_act",
        .route_rows => "nvfp4_sm120_persistent_grouped_gemm_down_rows",
    };
}

fn buildProgram(b: *B, cfg: Config) cute.FinishError!void {
    return switch (cfg.n) {
        inline 8, 16, 32, 64, 128 => |n| switch (cfg.epilogue) {
            inline else => |epilogue| buildTiledProgram(b, cfg, n, epilogue),
        },
        else => std.debug.panic("unsupported NVFP4 tile N {d}", .{cfg.n}),
    };
}

fn buildTiledProgram(b: *B, cfg: Config, comptime n: usize, comptime epilogue: Epilogue) cute.FinishError!void {
    @setEvalBranchQuota(20_000);
    const plan: Plan = .of(cfg);
    const kernel_name = deviceName(epilogue);
    const public_name = b.name;

    b.beginFunction(kernel_name, .cuda_kernel);
    const map_type = b.tensorMapType();
    const d = try b.declareArgs(.{
        .map_a = .{ .mlir_type = .{ .type_ = map_type, .cuda_grid_constant = true } },
        .input_quant = .{ .ptr = cute.DType.i8 },
        .weight_scale = .{ .ptr = cute.DType.i8 },
        .input_scale = .{ .ptr = cute.DType.i8 },
        .schedule = .{ .ptr = cute.DType.i32 },
        .alpha = .{ .ptr = cute.DType.f32 },
        .route_inverse = .{ .ptr = cute.DType.i32 },
        // Up: the `[experts]` scales of the activations. Down: the `[routes]` routing weights.
        .act_scale = .{ .ptr = cute.DType.f32 },
        // The packed rows or the BF16 route rows.
        .out = .{ .ptr = cute.DType.i8 },
        // Up projection only: the scales of `out`.
        .out_scale = .{ .ptr = cute.DType.i8 },
    });
    b.setFunctionAttribute(.named(b.ctx, "cu_attrs", .dict(b.ctx, &.{.named(b.ctx, "max_dynamic_shared_size_bytes", b.devMaxSharedMemoryOptin())})));
    buildDevice(b, cfg, plan, n, epilogue, .{
        .map_a = b.tensorMapAddress(d.map_a),
        .input_quant = b.ptrToInt(d.input_quant, .i64),
        .weight_scale = b.ptrToInt(d.weight_scale, .i64),
        .input_scale = b.ptrToInt(d.input_scale, .i64),
        .schedule = b.ptrToInt(d.schedule, .i64),
        .alpha = b.ptrToInt(d.alpha, .i64),
        .route_inverse = b.ptrToInt(d.route_inverse, .i64),
        .act_scale = b.ptrToInt(d.act_scale, .i64),
        .out = b.ptrToInt(d.out, .i64),
        .out_scale = b.ptrToInt(d.out_scale, .i64),
    });
    b.endFunction(.{ threads, 1, 1 });

    b.beginFunction(public_name, .host);
    const byte: cute.DType = .i8;
    const host = switch (epilogue) {
        .act_nvfp4 => try b.declareArgs(.{
            .weight = .{ .ptr = byte },
            .schedule = .{ .ptr = cute.DType.i32 },
            .input_quant = .{ .ptr = byte },
            .weight_scale = .{ .ptr = byte },
            .input_scale = .{ .ptr = byte },
            .alpha = .{ .ptr = cute.DType.f32 },
            .route_inverse = .{ .ptr = cute.DType.i32 },
            .act_scale = .{ .ptr = cute.DType.f32 },
            .out = .{ .ptr = byte },
            .out_scale = .{ .ptr = byte },
        }),
        .route_rows => try b.declareArgs(.{
            .weight = .{ .ptr = byte },
            .schedule = .{ .ptr = cute.DType.i32 },
            .input_quant = .{ .ptr = byte },
            .weight_scale = .{ .ptr = byte },
            .input_scale = .{ .ptr = byte },
            .alpha = .{ .ptr = cute.DType.f32 },
            .route_inverse = .{ .ptr = cute.DType.i32 },
            .routing_weights = .{ .ptr = cute.DType.f32 },
            .out = .{ .ptr = cute.DType.bf16 },
        }),
    };
    // The weights as a byte matrix `[rows][k / 2]`; a box is the rows of one
    // tile by one stage along K. Columns past K read as zero.
    const row_bytes: u64 = @intCast(@divExact(cfg.k, 2));
    const box_bytes: u32 = @intCast(plan.s * 32);
    const map_a = b.encodeTensorMap(.{
        .data_type = .uint8,
        .rank = 2,
        .global_dims = .{ row_bytes, @intCast(cfg.experts * cfg.m), 1, 1, 1 },
        .global_strides = .{ row_bytes, 0, 0, 0 },
        .box_dims = .{ box_bytes, 128, 1, 1, 1 },
        .swizzle = .none,
    }, b.ptrToInt(host.weight, .i64));
    const one = b.constant(.i32, 1);
    const config = b.makeLaunchConfig(.{
        .grid = .{ b.constant(.i32, @as(i32, @intCast(plan.grid))), one, one },
        .block = .{ b.constant(.i32, threads), one, one },
        .dynamic_smem = b.kernelSmemSize(kernel_name),
        .stream = b.cudaStream(),
        .cluster = .{ one, one, one },
        .use_pdl = true,
    });
    const launch = switch (epilogue) {
        .act_nvfp4 => b.launchEx(kernel_name, config, .{
            map_a.map,  host.input_quant,   host.weight_scale, host.input_scale, host.schedule,
            host.alpha, host.route_inverse, host.act_scale,    host.out,         host.out_scale,
        }),
        .route_rows => b.launchEx(kernel_name, config, .{
            map_a.map,  host.input_quant,   host.weight_scale,    host.input_scale,                          host.schedule,
            host.alpha, host.route_inverse, host.routing_weights, b.recastPointer(host.out, .i8, .gmem, 16), host.input_scale,
        }),
    };
    b.returnHostStatus(b.cudaResultStatus(launch));
    b.endFunction(null);
}

/// Global addresses (i64) of the kernel operands.
const Operands = struct {
    map_a: V,
    input_quant: V,
    weight_scale: V,
    input_scale: V,
    schedule: V,
    alpha: V,
    route_inverse: V,
    act_scale: V,
    out: V,
    out_scale: V,
};

fn loadGlobal(b: *B, base: V, index: V) V {
    return b.loadWords(1, base.add(index.to(.i64).mul(4)), .global, .{})[0];
}

fn loadShared(b: *B, address: V) V {
    return b.loadWords(1, address, .shared, .{})[0];
}

/// `acc += A (16x64, rows) x B (8x64, columns)` with one E4M3 scale per 16
/// values of each row and column.
fn mma(b: *B, a: [4]V, bq: [2]V, acc: [4]V, sfa: V, sfb: V) [4]V {
    const zero = b.constant(.i16, 0);
    return b.inlinePtx(mma_ptx, &.{ .f32, .f32, .f32, .f32 }, &.{ a[0], a[1], a[2], a[3], bq[0], bq[1], acc[0], acc[1], acc[2], acc[3], sfa, sfb, zero, zero }, .{ .side_effects = false });
}

/// Copies `bytes` (a multiple of 16) from global to shared memory, completing
/// as many bytes of `barrier`'s transaction. The `shared::cluster` form of the
/// NVVM intrinsic compiles to a CUDA syscall on SM120, for which the driver
/// reserves several GB of device memory at the first launch.
fn bulkCopy(b: *B, destination: V, source: V, bytes: V, barrier: V) void {
    b.inlinePtx("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];", &.{}, &.{ destination, source, bytes, barrier }, .{ .side_effects = true });
}

/// Spins until phase `phase` of `barrier` completes. A stage turns over in
/// well under a microsecond, less than the suspending wait of `mbarrierWait`
/// takes to resume.
fn wait(b: *B, barrier: V, phase: V) void {
    var pending = b.openWhile(.{}, .{});
    pending.yieldBefore(b.mbarrierTryWait(barrier, phase, .{}).eq(false), .{});
    pending.yieldAfter(.{});
}

/// One 128xN tile of the static persistent schedule.
const Tile = struct {
    group: V,
    /// 128-row tile of the expert's weight rows.
    m: V,
    expert: V,
    /// Live rows of the group; none skips the tile.
    size: V,

    fn at(b: *B, cfg: Config, plan: Plan, schedule: V, work: V) Tile {
        const group = work.div(plan.m_tiles);
        const expert = loadGlobal(b, schedule, group);
        return .{
            .group = group,
            .m = work.rem(plan.m_tiles),
            .expert = expert,
            // Direct routes of other expert-parallel ranks carry expert -1.
            .size = if (cfg.direct) b.select(expert.ge(0), b.constant(.i32, 1), b.constant(.i32, 0)) else loadGlobal(b, schedule, group.add(cfg.groups)),
        };
    }
};

/// The next stage of the ring and the barrier phase it is at.
fn advance(b: *B, plan: Plan, index: V, phase: V) [2]V {
    const next = index.add(1);
    const wraps = next.eq(plan.stages);
    return .{ b.select(wraps, b.constant(.i32, 0), next), b.select(wraps, phase.bitXor(1), phase) };
}

fn buildDevice(b: *B, cfg: Config, plan: Plan, comptime n: usize, comptime epilogue: Epilogue, a: Operands) void {
    const ng = n / 8;
    const tid = b.threadIdx().x;
    const warp = tid.div(32);
    const lane = tid.rem(32);
    const base = b.ptrToInt(b.allocSmem(.i8, plan.smem_bytes, 128), .i32);
    const stage0 = base.add(stage_base);
    const zero = b.constant(.i32, 0);

    var init = b.openIf(tid.eq(0));
    for (0..@intCast(plan.stages)) |i| {
        b.mbarrierInit(base.add(8 * i), 1);
        b.mbarrierInit(base.add(plan.empty + 8 * @as(i64, @intCast(i))), consumer_warps);
    }
    b.fenceMbarrierInit();
    init.close();
    b.syncThreads();
    // The routing and the previous kernel write what this grid reads.
    b.waitForDependency();

    const total = if (cfg.direct) b.constant(.i32, cfg.groups * plan.m_tiles) else loadGlobal(b, a.schedule, b.constant(.i32, 2 * cfg.groups)).mul(plan.m_tiles);
    const first = b.blockIdx().x;

    // Producer: one thread streams the stages of every tile this CTA owns.
    var producer = b.openIf(tid.eq(consumer_threads));
    {
        var tiles = b.openWhile(.{ first, zero, b.constant(.i32, 1) }, .{ .i32, .i32, .i32 });
        tiles.yieldBefore(tiles.before_carried[0].lt(total), tiles.before_carried);
        const work = tiles.after_carried[0];
        const tile: Tile = .at(b, cfg, plan, a.schedule, work);
        var active = b.openIfElse(tile.size.gt(0), .{ .i32, .i32 });
        {
            const weight_row = tile.expert.mul(cfg.m).add(tile.m.mul(128));
            const scale_tile = tile.expert.mul(plan.m_tiles).add(tile.m).to(.i64).mul(plan.chunks);
            var fills = b.openFor(0, plan.fills, 1, .{ tiles.after_carried[1], tiles.after_carried[2] });
            {
                const index, const phase = fills.carried;
                const chunks = b.select(fills.iv.eq(plan.fills - 1), b.constant(.i32, plan.last), b.constant(.i32, plan.s));
                const chunk = fills.iv.mul(plan.s);
                const stage = stage0.add(index.mul(plan.stage_bytes));
                const full = base.add(index.mul(8));
                wait(b, base.add(plan.empty).add(index.mul(8)), phase);
                // The tensor-map box is a whole stage.
                b.mbarrierArriveExpectTx(full, chunks.mul(cfg.n * 32 + 1024).add(plan.s * 4096));
                b.cpAsyncBulkTensorSharedCtaGlobal(.{ .dst = stage, .tma_descriptor = a.map_a, .coordinates = &.{ chunk.mul(32), weight_row }, .mbar = full });
                bulkCopy(b, stage.add(plan.b), a.input_quant.add(tile.group.to(.i64).mul(plan.chunks).add(chunk).mul(cfg.n * 32)), chunks.mul(cfg.n * 32), full);
                bulkCopy(b, stage.add(plan.sfa), a.weight_scale.add(scale_tile.add(chunk).mul(512)), chunks.mul(512), full);
                bulkCopy(b, stage.add(plan.sfb), a.input_scale.add(tile.group.to(.i64).mul(plan.chunks).add(chunk).mul(512)), chunks.mul(512), full);
                fills.yield(advance(b, plan, index, phase));
            }
            active.yieldThen(fills.results);
        }
        active.yieldElse(.{ tiles.after_carried[1], tiles.after_carried[2] });
        tiles.yieldAfter(.{ work.add(plan.grid), active.results[0], active.results[1] });
    }
    producer.close();

    // Consumers: lane `4 g + t` holds rows `g` and `g + 8` of its warp's 16
    // and columns `2 t`, `2 t + 1` of each group of 8.
    var consumer = b.openIf(warp.lt(consumer_warps));
    {
        const g = lane.div(4);
        const t = lane.rem(4);
        const row = warp.mul(16).add(g);
        const row_bytes = plan.s * 32;
        const a_low = row.mul(row_bytes).add(t.mul(4));
        const a_high = a_low.add(8 * row_bytes);
        // Lanes with an even `t` carry the scales of row `g`, the others of row `g + 8`.
        const scale_row = row.add(t.rem(2).mul(8));
        const sfa_offset = scale_row.rem(32).mul(16).add(scale_row.div(32).mul(4));

        var tiles = b.openWhile(.{ first, zero, zero }, .{ .i32, .i32, .i32 });
        tiles.yieldBefore(tiles.before_carried[0].lt(total), tiles.before_carried);
        const work = tiles.after_carried[0];
        const tile: Tile = .at(b, cfg, plan, a.schedule, work);
        var active = b.openIfElse(tile.size.gt(0), .{ .i32, .i32 });
        {
            const groups_of_8 = tile.size.add(7).div(8);
            var state: [2 + 4 * ng]V = @splat(b.constant(.f32, 0));
            state[0] = tiles.after_carried[1];
            state[1] = tiles.after_carried[2];
            var fills = b.openFor(0, plan.fills, 1, state);
            {
                const index = fills.carried[0];
                const phase = fills.carried[1];
                const chunks = b.select(fills.iv.eq(plan.fills - 1), b.constant(.i32, plan.last), b.constant(.i32, plan.s));
                const stage = stage0.add(index.mul(plan.stage_bytes));
                wait(b, base.add(index.mul(8)), phase);
                var k = b.openFor(0, chunks, 1, fills.carried[2..].*);
                {
                    const at = stage.add(k.iv.mul(32));
                    const wa: [4]V = .{
                        loadShared(b, at.add(a_low)),
                        loadShared(b, at.add(a_high)),
                        loadShared(b, at.add(a_low).add(16)),
                        loadShared(b, at.add(a_high).add(16)),
                    };
                    const sfa = loadShared(b, stage.add(plan.sfa).add(k.iv.mul(512)).add(sfa_offset));
                    const columns = stage.add(plan.b).add(k.iv.mul(cfg.n * 32)).add(g.mul(32)).add(t.mul(8));
                    // The scales of columns `8 j + g`, j = m, m + 4, m + 8, m + 12, are one 16-byte slot of the 128x4 atom.
                    const column_scales = stage.add(plan.sfb).add(k.iv.mul(512)).add(g.mul(16));
                    var sfb: [@min(4, ng)][4]V = undefined;
                    inline for (&sfb, 0..) |*slot, m| slot.* = b.loadWords(4, column_scales.add(m * 128), .shared, .{});
                    var acc = k.carried;
                    inline for (0..ng) |j| {
                        var live = b.openIfElse(groups_of_8.gt(j), @as([4]cute.DType, @splat(.f32)));
                        const wb = b.loadWords(2, columns.add(j * 256), .shared, .{});
                        live.yieldThen(mma(b, wa, wb, acc[4 * j ..][0..4].*, sfa, sfb[j % 4][j / 4]));
                        live.yieldElse(acc[4 * j ..][0..4].*);
                        acc[4 * j ..][0..4].* = live.results;
                    }
                    k.yield(acc);
                }
                var releases = b.openIf(lane.eq(0));
                _ = b.mbarrierArrive(base.add(plan.empty).add(index.mul(8)), .{});
                releases.close();
                const next = advance(b, plan, index, phase);
                var after: [2 + 4 * ng]V = undefined;
                after[0] = next[0];
                after[1] = next[1];
                after[2..].* = k.results;
                fills.yield(after);
            }
            const acc: [4 * ng]V = fills.results[2..].*;
            const alpha = loadGlobal(b, a.alpha, tile.expert).bitCast(.f32);
            const epi = base.add(plan.epi);
            switch (epilogue) {
                .route_rows => storeRows(b, cfg, n, a, tile, epi, groups_of_8, acc, alpha, row, t, tid),
                .act_nvfp4 => storeActivations(b, cfg, plan, n, a, tile, epi, groups_of_8, acc, alpha, row, g, t, tid),
            }
            active.yieldThen(.{ fills.results[0], fills.results[1] });
        }
        active.yieldElse(.{ tiles.after_carried[1], tiles.after_carried[2] });
        tiles.yieldAfter(.{ work.add(plan.grid), active.results[0], active.results[1] });
    }
    consumer.close();
    // The rows this CTA owns are complete: release the next kernel.
    b.launchDependents();
}

/// Down epilogue: the tile as BF16 `[n][128]` in shared memory, then stored
/// in 16-byte runs to the rows of its routes.
fn storeRows(b: *B, cfg: Config, comptime n: usize, a: Operands, tile: Tile, epi: V, groups_of_8: V, acc: [n / 2]V, alpha: V, row: V, t: V, tid: V) void {
    // Lane `c % 32` of each warp loads the routing weight of row `c`: the
    // reference rounds the weighted rows to BF16.
    const lane = tid.rem(32);
    var weights: [(n + 31) / 32]V = undefined;
    inline for (&weights, 0..) |*weight, r| {
        const column = lane.add(32 * r);
        var live = b.openIfElse(column.lt(tile.size), [1]cute.DType{.f32});
        const route = if (cfg.direct) tile.group else loadGlobal(b, a.route_inverse, tile.group.mul(cfg.n).add(column));
        live.yieldThen(.{loadGlobal(b, a.act_scale, route).bitCast(.f32).mul(alpha)});
        live.yieldElse(.{b.constant(.f32, 0)});
        weight.* = live.results[0];
    }
    inline for (0..n / 8) |j| {
        var live = b.openIf(groups_of_8.gt(j));
        inline for (0..2) |h| {
            const column = t.mul(2).add(8 * j + h);
            const weight = b.shuffleIdx(weights[j / 4], t.mul(2).add((8 * j) % 32 + h));
            const address = epi.add(column.mul(128).add(row).mul(2));
            b.storeHalf(address, .shared, b.f32ToBf16Bits(acc[4 * j + h].mul(weight)));
            b.storeHalf(address.add(16), .shared, b.f32ToBf16Bits(acc[4 * j + 2 + h].mul(weight)));
        }
        live.close();
    }
    b.barrierCtaSyncAligned(1, consumer_threads);
    inline for (0..(n * 16 + consumer_threads - 1) / consumer_threads) |pass| {
        const run = tid.add(pass * consumer_threads);
        const column = run.div(16);
        var live = b.openIf(column.lt(tile.size));
        const route = if (cfg.direct) tile.group else loadGlobal(b, a.route_inverse, tile.group.mul(cfg.n).add(column));
        const address = a.out.add(route.to(.i64).mul(cfg.m).add(tile.m.mul(128)).mul(2)).add(run.rem(16).mul(16));
        b.storeWords(4, address, .global, b.loadWords(4, epi.add(run.mul(16)), .shared, .{}));
        live.close();
    }
    // The next tile overwrites the copy.
    b.barrierCtaSyncAligned(1, consumer_threads);
}

/// Up epilogue: the activated tile as BF16 `[n][64]` in shared memory, then
/// one thread per 16-value block quantizes it into the down GEMM's operands.
fn storeActivations(b: *B, cfg: Config, plan: Plan, comptime n: usize, a: Operands, tile: Tile, epi: V, groups_of_8: V, acc: [n / 2]V, alpha: V, row: V, g: V, t: V, tid: V) void {
    // Gate rows are even: their lanes take the up values from four lanes up.
    const gate_lane = g.rem(2).eq(0);
    const activation = row.div(2);
    inline for (0..n / 8) |j| {
        var live = b.openIf(groups_of_8.gt(j));
        inline for (0..2) |h| {
            inline for (0..2) |half| {
                // The reference rounds the projection to BF16.
                const gate = acc[4 * j + 2 * half + h].mul(alpha).to(.bf16).to(.f32);
                const up = b.shuffleXor(gate, 4);
                const argument = switch (cfg.activation) {
                    .swiglu => gate,
                    // gelu_tanh(x) = x * sigmoid(2 * sqrt(2 / pi) * (x + 0.044715 x^3))
                    .geglu_tanh => gate.add(gate.mul(gate).mul(gate).mul(0.044715)).mul(1.5957691216057308),
                };
                const sigmoid = b.rcpApprox(b.exp2Approx(argument.mul(-std.math.log2e)).add(1.0));
                // The NVFP4 quantizer reads BF16 activations.
                var stores = b.openIf(gate_lane);
                const column = t.mul(2).add(8 * j + h);
                b.storeHalf(epi.add(column.mul(64).add(activation).add(4 * half).mul(2)), .shared, b.f32ToBf16Bits(gate.mul(sigmoid).mul(up)));
                stores.close();
            }
        }
        live.close();
    }
    b.barrierCtaSyncAligned(1, consumer_threads);
    const global = loadGlobal(b, a.act_scale, tile.expert).bitCast(.f32);
    inline for (0..(n * 4 + consumer_threads - 1) / consumer_threads) |pass| {
        const slot = tid.add(pass * consumer_threads);
        const column = slot.div(4);
        const block = slot.rem(4);
        var live = b.openIf(column.lt(tile.size));
        const source = epi.add(column.mul(64).add(block.mul(16)).mul(2));
        var values: [16]V = undefined;
        inline for (0..2) |i| {
            const pairs = b.loadWords(4, source.add(16 * i), .shared, .{});
            inline for (0..4) |w| {
                values[8 * i + 2 * w] = pairs[w].shl(16).bitCast(.f32);
                values[8 * i + 2 * w + 1] = pairs[w].bitAnd(@as(i32, @bitCast(@as(u32, 0xffff0000)))).bitCast(.f32);
            }
        }
        var maximum = values[0].abs();
        for (values[1..]) |value| maximum = maximum.maximum(value.abs());
        const scale = nvfp4.blockScale(b, maximum, global);
        for (&values) |*value| value.* = value.*.mul(scale.multiplier);
        // Words `2 block` and `2 block + 1` of chunk `tile.m` of the down GEMM's K, as
        // MMA fragments: word `w` is half `w / 4` of the fragment of lane `w % 4`.
        const address = a.out.add(tile.group.mul(plan.m_tiles).add(tile.m).to(.i64).mul(cfg.n).add(column).mul(32)).add(block.rem(2).mul(16)).add(block.div(2).mul(4));
        b.storeWords(1, address, .global, .{b.packFp4x8(values[0..8].*)});
        b.storeWords(1, address.add(8), .global, .{b.packFp4x8(values[8..16].*)});
        const scale_address = a.out_scale
            .add(tile.group.mul(plan.m_tiles).add(tile.m).to(.i64).mul(512))
            .add(column.rem(32).mul(16).add(column.div(32).mul(4)).add(block));
        b.inlinePtx("st.global.u8 [$0], $1;", &.{}, &.{ scale_address, scale.bits }, .{ .side_effects = true });
        live.close();
    }
    // The next tile overwrites the copy.
    b.barrierCtaSyncAligned(1, consumer_threads);
}

test "SM120 NVFP4 GEMM programs emit for every tile width" {
    inline for (tile_widths) |n| {
        inline for (.{ .{ UpQuantized, Epilogue.act_nvfp4, 1408, 2816 }, .{ DownRows, Epilogue.route_rows, 2816, 704 } }) |program| {
            const cfg: Config = .{
                .experts = 128,
                .m = program[2],
                .n = n,
                .k = program[3],
                .groups = if (n == 8) 8 else 191,
                .epilogue = program[1],
                .routes = if (n == 8) 8 else 512,
                .direct = n == 8,
                .activation = .geglu_tanh,
            };
            const ir = try program[0].emit(std.testing.allocator, cfg);
            defer std.testing.allocator.free(ir);
            try std.testing.expect(std.mem.indexOf(u8, ir, deviceName(program[1])) != null);
            try std.testing.expect(std.mem.indexOf(u8, ir, "cuda.launch_ex") != null);
            try std.testing.expect(std.mem.indexOf(u8, ir, "kind::mxf4nvf4") != null);
        }
    }
}
