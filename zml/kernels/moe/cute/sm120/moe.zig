//! SM120 CuTe MoE, NVFP4 x NVFP4: the pipeline of `sm10x/moe.zig` with the
//! warp-MMA GEMMs of `persistent_nvfp4.zig`. Routing, the routed input
//! quantization and the top-k reduction are the SM100 kernels, which do not
//! depend on the architecture.
const std = @import("std");

const ApiOptions = @import("zml/kernels/moe/api").Options;
const stdx = @import("stdx");
const zml = @import("zml/core");

const sm10x = @import("../sm10x/moe.zig");
const quantize = @import("../sm10x/nvfp4.zig");
const reduce = @import("../sm10x/reduce.zig");
pub const nvfp4_persistent = @import("persistent_nvfp4.zig");

pub const Options = struct {
    activation: nvfp4_persistent.Activation,
    /// GEMM tile N; null selects it from the batch size.
    tile_n: ?i64 = null,

    /// `opts` must pass `validateOptions`.
    pub fn of(opts: ApiOptions) Options {
        return .{ .activation = switch (opts.activation) {
            .swiglu => .swiglu,
            .geglu_tanh => .geglu_tanh,
            else => unreachable,
        } };
    }
};

/// The warp-MMA GEMMs of SM120, which only exist for NVFP4.
pub fn isAvailable(platform: *const zml.Platform) bool {
    if (platform.target != .cuda) return false;
    const cc = zml.platform.cuda.computeCapability(platform) orelse return false;
    return cc.major == 12;
}

pub fn validateOptions(opts: ApiOptions) void {
    switch (opts.activation) {
        .swiglu => |swiglu| stdx.debug.assert(swiglu.limit == null and swiglu.bias == null and swiglu.scale == null, "cute SM120 backend requires a plain swiglu", .{}),
        .geglu_tanh => {},
        else => stdx.debug.panic("cute SM120 backend only accepts swiglu and geglu_tanh activations, got {}", .{opts.activation}),
    }
    stdx.debug.assert(!opts.quantize_input and opts.nvfp4_input_scale == .largest_maps_to_six, "cute SM120 backend scales calibrated NVFP4 activation blocks by amax/6", .{});
    // The down epilogue applies the routing weights.
    stdx.debug.assert(opts.routing_weight_placement == .after_down, "cute SM120 backend only supports routing_weight_placement = .after_down, got {}", .{opts.routing_weight_placement});
}

pub fn validateShapes(hidden: i64, intermediate: i64) void {
    stdx.debug.assert(@rem(hidden, 128) == 0, "cute SM120 NVFP4 backend expects hidden to be a multiple of 128, got {}", .{hidden});
    stdx.debug.assert(@rem(intermediate, nvfp4_persistent.k_chunk) == 0, "cute SM120 NVFP4 backend expects intermediate to be a multiple of {}, got {}", .{ nvfp4_persistent.k_chunk, intermediate });
}

/// GEMM tile N: the expected routes of one expert, so that each expert's
/// weight tiles are read once per group instead of once per few rows.
fn tileN(tokens: i64, experts: i64, topk: i64) i64 {
    if (sm10x.isDirect(tokens)) return 8;
    const per_expert = std.math.divCeil(i64, tokens * topk, experts) catch unreachable;
    return @intCast(std.math.clamp(std.math.ceilPowerOfTwoAssert(u64, @intCast(per_expert)), 8, 128));
}

/// `[tokens, hidden]` BF16 output of the NVFP4 MoE layer. `a.w1` interleaves
/// gate and up rows one by one.
pub fn forwardNvfp4(tokens: i64, hidden: i64, intermediate: i64, experts: i64, topk: i64, a: sm10x.Nvfp4Inputs, opts: Options) zml.Tensor {
    validateShapes(hidden, intermediate);
    const n = opts.tile_n orelse tileN(tokens, experts, topk);
    const direct = sm10x.isDirect(tokens);
    const routes = tokens * topk;
    const flat_ids = a.ids.convert(.i32).reshape(.{routes});
    // Ordered: the quantizer below writes a quarter of a 128-byte line per
    // row and chunk. With the rows of a group filled by neighbouring tokens,
    // those lines complete while still cached; in the arbitrary order of the
    // atomic routing they do not, which costs 3x on the whole kernel.
    const routing = sm10x.route(tokens, experts, topk, n, direct, true, a.ids);
    const route_map = routing.route_map orelse flat_ids;

    const up_cfg: nvfp4_persistent.Config = .{
        .experts = experts,
        .m = 2 * intermediate,
        .n = n,
        .k = hidden,
        .groups = routing.groups,
        .persistent_ctas = @intCast(sm10x.persistentCtas()),
        .epilogue = .act_nvfp4,
        .routes = routes,
        .activation = opts.activation,
        .direct = direct,
    };
    var down_cfg = up_cfg;
    down_cfg.m = hidden;
    down_cfg.k = intermediate;
    down_cfg.epilogue = .route_rows;

    const q1 = quantize.groupedQuantize(a.x, route_map, flat_ids, a.act1, .{
        .tokens = tokens,
        .hidden = hidden,
        .topk = topk,
        .experts = experts,
        .group_size = n,
        .capacity = routing.groups,
        .direct = direct,
        .layout = .fragments,
    });
    const q2 = nvfp4_persistent.upQuantized(up_cfg, .{
        .weight = a.w1,
        .schedule = routing.schedule,
        .input_quant = q1.q,
        .weight_scale = a.s1.bitCast(.u8),
        .input_scale = q1.s,
        .alpha = a.alpha1,
    }, routing.route_inverse, a.act2);
    const down = nvfp4_persistent.downRows(down_cfg, .{
        .weight = a.w2,
        .schedule = routing.schedule,
        .input_quant = q2.q,
        .weight_scale = a.s2.bitCast(.u8),
        .input_scale = q2.s,
        .alpha = a.alpha2,
    }, routing.route_inverse, a.routing_weights.convert(.f32).reshape(.{routes}));
    return reduce.topk(down, route_map, .{
        .tokens = tokens,
        .hidden = hidden,
        .topk = topk,
        .columns_per_cta = reduce.columnsPerCta(tokens, hidden),
    });
}

test {
    _ = nvfp4_persistent;
}
