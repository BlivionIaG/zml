//! GLP projective steering for ZML models.
//!
//! `h <- h - sum_j alpha_j (h . d_j) d_j`, applied to the accumulated residual
//! stream after a decoder layer. The formula matches GLP's `project` mode:
//! directions stay unit-norm and the strength is a separate runtime alpha, so
//! the file can be re-used at different doses without re-quantising anything.
//!
//! A vector is loaded with `spec.parse`, validated against the model's hidden
//! size and depth, and applied by `Kernel`, which compiles one small graph and
//! runs it between the existing per-layer kernels.

const std = @import("std");

const zml = @import("zml/core");
const Buffer = zml.Buffer;
const Tensor = zml.Tensor;

pub const gguf = @import("gguf.zig");
pub const spec = @import("spec.zig");
pub const capture = @import("capture.zig");
pub const Vector = spec.Vector;
pub const Layer = spec.Layer;
pub const Limits = spec.Limits;
pub const WriteOptions = spec.WriteOptions;
pub const BaseModel = spec.BaseModel;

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
    const coefficients = hidden.dot(input.directions.transpose(.{ .d, .rank }), .d);
    const scaled = coefficients.mul(input.alphas.broad(coefficients.shape()));
    const delta = scaled.dot(input.directions, .rank);
    return .{ .hidden = hidden.sub(delta).convert(dtype) };
}

/// Read the last token of `hidden` (`{ .batch = 1, .seq, .d }`) into the
/// capture's row for this layer. A failed host read disables the capture
/// instead of aborting generation.
pub fn captureLayer(capture_: *capture.Capture, allocator: std.mem.Allocator, io: std.Io, layer_index: usize, hidden: Buffer, row: usize) void {
    if (capture_.disabled) return;
    const slice = hidden.toSliceAlloc(allocator, io) catch |e| {
        std.log.warn("glp capture: {s}", .{@errorName(e)});
        capture_.disabled = true;
        return;
    };
    defer slice.free(allocator);

    const shape = hidden.shape();
    const width: usize = @intCast(shape.dim(.d));
    const dtype = shape.dtype();
    const element_size: usize = @intCast(dtype.sizeOf());
    if (width != capture_.width or layer_index >= capture_.num_layers or row >= shape.dim(.seq) or !dtype.isFloat()) {
        capture_.disabled = true;
        return;
    }
    const offset = row * width * element_size;
    if (slice.bytes.len < offset + width * element_size) {
        capture_.disabled = true;
        return;
    }
    for (0..width) |i| {
        const bytes = slice.bytes[offset + i * element_size ..];
        const value: f32 = switch (dtype) {
            .f32 => @bitCast(std.mem.readInt(u32, bytes[0..4], .little)),
            .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, bytes[0..2], .little)) << 16),
            .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[0..2], .little)))),
            else => unreachable,
        };
        capture_.rows[layer_index * width + i] = value;
    }
}

/// One steered layer: its direction stack and effective per-direction alphas.
pub const LayerSteering = struct {
    index: u32,
    rank: u8,
    direction_shape: zml.Shape,
    alpha_shape: zml.Shape,
    /// Owned host copy; device buffers borrow it only during creation.
    alphas: []f32,
    direction_buffer: Buffer,
    alpha_buffer: Buffer,

    pub fn deinit(self: *LayerSteering) void {
        self.direction_buffer.deinit();
        self.alpha_buffer.deinit();
        self.alphas = &.{};
    }
};

pub fn prepareLayer(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    vector: *const Vector,
    layer: *const Layer,
    alpha_override: ?f32,
) !LayerSteering {
    const alphas = try allocator.alloc(f32, vector.rank);
    errdefer allocator.free(alphas);
    vector.alphas(layer, alpha_override, alphas);

    const direction_shape = zml.Shape.init(.{ .rank = vector.rank, .d = vector.width }, .f32);
    const alpha_shape = zml.Shape.init(.{ .rank = vector.rank }, .f32);

    var direction_buffer = try Buffer.fromBytes(io, platform, direction_shape, std.mem.sliceAsBytes(layer.directions));
    errdefer direction_buffer.deinit();
    var alpha_buffer = try Buffer.fromBytes(io, platform, alpha_shape, std.mem.sliceAsBytes(alphas));
    errdefer alpha_buffer.deinit();

    return .{
        .index = layer.index,
        .rank = vector.rank,
        .direction_shape = direction_shape,
        .alpha_shape = alpha_shape,
        .alphas = alphas,
        .direction_buffer = direction_buffer,
        .alpha_buffer = alpha_buffer,
    };
}

/// Compiled projection for one hidden-state shape (prefill seqlen or decode 1).
/// The executable is heap-stored because the runner borrows it.
pub const Kernel = struct {
    exe: *zml.FnExe(apply),
    runner: zml.FnExe(apply).Runner(.{}),

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        hidden_shape: zml.Shape,
        rank: u8,
        width: usize,
        program_name: []const u8,
    ) !Kernel {
        const exe = try allocator.create(zml.FnExe(apply));
        errdefer allocator.destroy(exe);
        exe.* = try zml.FnExe(apply).compile(allocator, io, platform, .{
            .program_name = program_name,
        }, .{.{
            .hidden = Tensor.fromShape(hidden_shape),
            .directions = Tensor.init(.{ .rank = rank, .d = width }, .f32),
            .alphas = Tensor.init(.{ .rank = rank }, .f32),
        }});
        errdefer exe.deinit();
        return .{ .exe = exe, .runner = try exe.runner(allocator) };
    }

    pub fn deinit(self: *Kernel, allocator: std.mem.Allocator) void {
        self.runner.deinit(allocator);
        self.exe.deinit();
        allocator.destroy(self.exe);
    }

    /// Projects `hidden` in place (one new device buffer per call).
    pub fn run(self: *Kernel, io: std.Io, hidden: *Buffer, layer: *const LayerSteering) void {
        var output: Buffer = undefined;
        self.runner.run(io, .{
            .inputs = .{
                .hidden = hidden.*,
                .directions = layer.direction_buffer,
                .alphas = layer.alpha_buffer,
            },
            .outputs = .{ .hidden = &output },
        }, .{});
        hidden.deinit();
        hidden.* = output;
    }
};

/// Compile-time tensor tags for the projection graph; exported so callers can
/// build matching `Tensor`s when compiling a kernel by hand.
pub const tags = struct {
    pub const batch: zml.Shape.Tag = .batch;
    pub const seq: zml.Shape.Tag = .seq;
    pub const d: zml.Shape.Tag = .d;
    pub const rank: zml.Shape.Tag = .rank;
};

/// Per-session steering state: one device buffer per steered layer plus the
/// runner that applies them between decoder-layer kernels.
pub const Runtime = struct {
    allocator: std.mem.Allocator,
    runner: zml.FnExe(apply).Runner(.{}),
    layers: []LayerSteering,
    /// Dense layer index -> entry in `layers`, null when the vector does not
    /// steer that layer.
    lookup: []?usize,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        exe: *const zml.FnExe(apply),
        vector: *const Vector,
        alpha_override: ?f32,
        num_layers: usize,
    ) !Runtime {
        const lookup = try allocator.alloc(?usize, num_layers);
        errdefer allocator.free(lookup);
        @memset(lookup, null);

        const layers = try allocator.alloc(LayerSteering, vector.layers.len);
        var count: usize = 0;
        errdefer {
            for (layers[0..count]) |*prepared| {
                prepared.direction_buffer.deinit();
                prepared.alpha_buffer.deinit();
                allocator.free(prepared.alphas);
            }
            allocator.free(layers);
        }
        for (vector.layers) |*layer| {
            layers[count] = try prepareLayer(allocator, io, platform, vector, layer, alpha_override);
            lookup[layer.index] = count;
            count += 1;
        }

        var runner = try exe.runner(allocator);
        errdefer runner.deinit(allocator);

        return .{ .allocator = allocator, .runner = runner, .layers = layers, .lookup = lookup };
    }

    pub fn deinit(self: *Runtime) void {
        self.runner.deinit(self.allocator);
        for (self.layers) |*layer| {
            layer.direction_buffer.deinit();
            layer.alpha_buffer.deinit();
            self.allocator.free(layer.alphas);
        }
        self.allocator.free(self.layers);
        self.allocator.free(self.lookup);
    }

    /// Projects `hidden` at `layer_index`, no-op when that layer is unsteered.
    pub fn projectLayer(self: *Runtime, io: std.Io, layer_index: usize, hidden: *Buffer) void {
        const entry = self.lookup[layer_index] orelse return;
        const layer = &self.layers[entry];
        var output: Buffer = undefined;
        self.runner.run(io, .{
            .inputs = .{
                .hidden = hidden.*,
                .directions = layer.direction_buffer,
                .alphas = layer.alpha_buffer,
            },
            .outputs = .{ .hidden = &output },
        }, .{});
        hidden.deinit();
        hidden.* = output;
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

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

    var output: Buffer = undefined;
    runner.run(io, .{
        .inputs = .{ .hidden = hidden, .directions = direction_buffer, .alphas = alpha_buffer },
        .outputs = .{ .hidden = &output },
    }, .{ .wait = true });
    hidden.deinit();
    hidden = output;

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
