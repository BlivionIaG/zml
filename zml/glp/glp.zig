//! GLP projective steering for ZML models.
//!
//! `h <- h - sum_j alpha_j (h . d_j) d_j`, applied to the accumulated residual
//! stream after a decoder layer. The formula matches GLP's `project` mode:
//! directions stay unit-norm and the strength is a separate runtime alpha, so
//! the file can be re-used at different doses without re-quantising anything.
//!
//! A vector is loaded with `spec.parse`, validated against the model's hidden
//! size and depth, uploaded once via `Buffers`, and applied per session by
//! `Runner`, which runs one compiled graph between the existing per-layer kernels.

const std = @import("std");

const zml = @import("zml/core");
const Buffer = zml.Buffer;
const Tensor = zml.Tensor;

pub const gguf = @import("gguf.zig");
pub const spec = @import("spec.zig");
pub const capture = @import("capture.zig");
pub const Vector = spec.Vector;
pub const Limits = spec.Limits;

pub const Apply = struct {
    hidden: Tensor,
    directions: Tensor,
    alphas: Tensor,
};

pub const ApplyResult = struct {
    hidden: Tensor,
};

/// `hidden`: `{ .batch, .seq, .d }`
/// `directions`: `{ .rank, .d }`
/// `alphas`: `{ .rank }`
///
/// The projection runs in f32 (the spec's apply site) and returns the input
/// dtype. `rank` is static, so a rank-1 file simply has a one-row stack.
pub fn apply(input: Apply) ApplyResult {
    std.debug.assert(input.hidden.shape().hasTags(.{ .batch, .seq, .d }));
    std.debug.assert(input.directions.shape().hasTags(.{ .rank, .d }));
    std.debug.assert(input.alphas.shape().hasTags(.{.rank}));

    const dtype = input.hidden.dtype();
    const hidden = input.hidden.convert(.f32);
    const coefficients = hidden.dot(input.directions, .d);
    const scaled = coefficients.mul(input.alphas.broad(coefficients.shape()));
    const delta = scaled.dot(input.directions, .rank);
    return .{ .hidden = hidden.sub(delta).convert(dtype).reuseBuffer(input.hidden) };
}

/// One steered layer: its direction stack and effective per-direction alphas.
pub const LayerSteering = struct {
    direction_buffer: Buffer,
    alpha_buffer: Buffer,

    fn deinit(self: *LayerSteering) void {
        self.direction_buffer.deinit();
        self.alpha_buffer.deinit();
    }
};

fn prepareLayer(
    io: std.Io,
    platform: *const zml.Platform,
    vector: *const Vector,
    layer: *const spec.Layer,
) !LayerSteering {
    var alpha_storage: [255]f32 = undefined;
    const alphas = alpha_storage[0..vector.rank];
    vector.alphas(layer, null, alphas);

    const direction_shape = zml.Shape.init(.{ .rank = vector.rank, .d = vector.width }, .f32);
    const alpha_shape = zml.Shape.init(.{ .rank = vector.rank }, .f32);

    var direction_buffer = try Buffer.fromBytes(io, platform, direction_shape, std.mem.sliceAsBytes(layer.directions));
    errdefer direction_buffer.deinit();
    var alpha_buffer = try Buffer.fromBytes(io, platform, alpha_shape, std.mem.sliceAsBytes(alphas));
    errdefer alpha_buffer.deinit();

    return .{
        .direction_buffer = direction_buffer,
        .alpha_buffer = alpha_buffer,
    };
}

/// Device-resident direction and alpha buffers uploaded once per compiled model.
pub const Buffers = struct {
    allocator: std.mem.Allocator,
    layers: []LayerSteering,
    /// Dense layer index -> entry in `layers`, null when the vector does not
    /// steer that layer.
    lookup: []?usize,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        vector: *const Vector,
        num_layers: usize,
    ) !Buffers {
        const lookup = try allocator.alloc(?usize, num_layers);
        errdefer allocator.free(lookup);
        @memset(lookup, null);

        const layers = try allocator.alloc(LayerSteering, vector.layers.len);
        var count: usize = 0;
        errdefer {
            for (layers[0..count]) |*prepared| prepared.deinit();
            allocator.free(layers);
        }
        for (vector.layers) |*layer| {
            layers[count] = try prepareLayer(io, platform, vector, layer);
            lookup[layer.index] = count;
            count += 1;
        }

        return .{ .allocator = allocator, .layers = layers, .lookup = lookup };
    }

    pub fn deinit(self: *Buffers) void {
        for (self.layers) |*layer| layer.deinit();
        self.allocator.free(self.layers);
        self.allocator.free(self.lookup);
    }
};

/// Per-session steering runner referencing shared `Buffers`.
pub const Runner = struct {
    buffers: *const Buffers,
    runner: zml.FnExe(apply).Runner(.{}),

    pub fn init(
        allocator: std.mem.Allocator,
        exe: *const zml.FnExe(apply),
        buffers: *const Buffers,
    ) !Runner {
        return .{
            .buffers = buffers,
            .runner = try exe.runner(allocator),
        };
    }

    pub fn deinit(self: *Runner, allocator: std.mem.Allocator) void {
        self.runner.deinit(allocator);
    }

    /// Projects `hidden` in place at `layer_index`, no-op when unsteered.
    pub fn projectLayer(self: *Runner, io: std.Io, layer_index: usize, hidden: *Buffer) void {
        const entry = self.buffers.lookup[layer_index] orelse return;
        const layer = &self.buffers.layers[entry];
        self.runner.run(io, .{
            .inputs = .{
                .hidden = hidden.*,
                .directions = layer.direction_buffer,
                .alphas = layer.alpha_buffer,
            },
            .outputs = .{ .hidden = hidden },
        }, .{});
    }
};

const testing = std.testing;

test {
    // Pull the sibling modules into the test build so their test declarations
    // are collected by `zig test`. The runner only sees files that are
    // semantically analyzed from the root module.
    std.testing.refAllDecls(gguf);
    std.testing.refAllDecls(spec);
    std.testing.refAllDecls(capture);
}

test "projection removes the direction component and keeps the rest" {
    const platform = zml.testing.env();
    const allocator = testing.allocator;
    const io = testing.io;

    const hidden_shape = zml.Shape.init(.{ .batch = 2, .seq = 2, .d = 4 }, .f32);
    var exe = try zml.FnExe(apply).compile(allocator, io, platform, .{ .program_name = "glp_test_projection" }, .{.{
        .hidden = Tensor.fromShape(hidden_shape),
        .directions = Tensor.init(.{ .rank = 2, .d = 4 }, .f32),
        .alphas = Tensor.init(.{ .rank = 2 }, .f32),
    }});
    defer exe.deinit();
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);

    const d = [_]f32{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
    };
    var alphas = [_]f32{ 1.0, 0.5 };
    var direction_buffer = try Buffer.fromBytes(io, platform, zml.Shape.init(.{ .rank = 2, .d = 4 }, .f32), std.mem.sliceAsBytes(&d));
    defer direction_buffer.deinit();
    var alpha_buffer = try Buffer.fromBytes(io, platform, zml.Shape.init(.{ .rank = 2 }, .f32), std.mem.sliceAsBytes(&alphas));
    defer alpha_buffer.deinit();

    const input = [_]f32{
        2.0, 4.0, 1.0, -1.0,
        0.5, 0.0, 3.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        0.0, 0.0, 0.0, 0.0,
    };
    var hidden = try Buffer.fromBytes(io, platform, hidden_shape, std.mem.sliceAsBytes(&input));
    defer hidden.deinit();

    runner.run(io, .{
        .inputs = .{ .hidden = hidden, .directions = direction_buffer, .alphas = alpha_buffer },
        .outputs = .{ .hidden = &hidden },
    }, .{ .wait = true });

    var expected: [16]f32 = undefined;
    for (0..4) |t| {
        const h = input[t * 4 ..][0..4];
        for (0..4) |i| expected[t * 4 + i] = h[i] - (alphas[0] * h[0] * d[i] + alphas[1] * h[1] * d[4 + i]);
    }

    const expected_slice = zml.Slice.init(hidden_shape, std.mem.sliceAsBytes(&expected));
    try zml.testing.expectClose(io, hidden, expected_slice, .{
        .absolute_tolerance = std.math.floatEps(f32) * 16,
        .relative_tolerance = std.math.floatEps(f32) * 16,
        .minimum_close_fraction = 1.0,
    });
}
