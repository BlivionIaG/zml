//! GLP vector tooling: inspect a vector, derive one from paired activation
//! captures, or emit a deterministic smoke vector.
//!
//! Derivation expects `pos-*.zmlh` / `neg-*.zmlh` files written by
//! `llm --dump-hidden=<path>`; the direction for each layer is the normalized
//! difference of the last-token residual means.

const std = @import("std");
const stdx = @import("stdx");
const zml = @import("zml");
const glp = zml.glp;
const bazel = @import("bazel");

comptime {
    // Pull the Bazel runfiles initializer into the binary; zig_binary links
    // the C constructor that calls it.
    _ = bazel._bazel_runfiles_init_impl;
}

const log = std.log.scoped(.glp);

const Cli = union(enum) {
    /// Print the metadata and layer list of a GLP file.
    inspect: struct {
        positional: struct {
            vector: []const u8,
        },
    },
    /// Turn paired activation captures into a rank-1 GLP vector.
    derive: struct {
        positional: struct {
            acts: []const u8,
        },
        out: []const u8,
        layers: ?[]const u8 = null,
        alpha: f32 = 1.0,
        base_model: ?[]const u8 = null,
        base_revision: ?[]const u8 = null,
        contrast: []const u8 = "pos-neg",
    },
    /// Write a deterministic orthonormal-basis vector (plumbing smoke test).
    smoke: struct {
        out: []const u8,
        width: usize,
        layers: []const u8 = "1-23",
        rank: u8 = 1,
        alpha: f32 = 1.0,
    },

    pub const help =
        \\ Usage:
        \\   glp inspect <vector.gguf>
        \\   glp derive <acts-dir> --out=<vector.gguf> [options]
        \\   glp smoke --out=<vector.gguf> --width=<n> [options]
        \\
        \\ derive options:
        \\   --layers=<1-23 | 10,12,14>  Layers to steer (default: 1..N-1; layer 0 omitted by default)
        \\   --alpha=<float>             glp.alpha_default (default: 1.0)
        \\   --base-model=<org/name>     Checkpoint recorded in general.base_model.0.name
        \\   --base-revision=<sha>       Checkpoint revision
        \\   --contrast=<label>          Contrast recorded in glp.contrast
        \\
        \\ smoke options:
        \\   --width=<n>                 Hidden size (required)
        \\   --layers=<range>            Layers to steer (default: 1-23)
        \\   --rank=<k>                  Basis rank (default: 1)
        \\
    ;
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const cli = stdx.flags.parse(init.minimal.args, Cli);

    switch (cli) {
        .inspect => |args| try inspect(allocator, io, args.positional.vector),
        .derive => |args| try derive(allocator, io, args),
        .smoke => |args| try smoke(allocator, io, args),
    }
}

fn readFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const length = try file.length(io);
    var buffer: [4096]u8 = undefined;
    var reader = file.reader(io, &buffer);
    return reader.interface.readAlloc(allocator, length);
}

fn writeFile(io: std.Io, path: []const u8, bytes: []const u8) !void {
    var file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var buffer: [4096]u8 = undefined;
    var writer = file.writer(io, &buffer);
    try writer.interface.writeAll(bytes);
    try writer.interface.flush();
}

fn inspect(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !void {
    const bytes = try readFile(allocator, io, path);
    defer allocator.free(bytes);
    var vector = try glp.spec.parse(allocator, bytes, .{});
    defer vector.deinit();

    std.debug.print("{s}: mode={s} spec_version={d} hook={s} rank={d} width={d}\n", .{
        path,
        vector.mode,
        vector.spec_version,
        glp.spec.hook_point,
        vector.rank,
        vector.width,
    });
    std.debug.print("  alpha_default={d} dir_scales={d} steered_layers={d}\n", .{
        vector.alpha_default,
        vector.dir_scales.len,
        vector.layers.len,
    });
    for (vector.layers) |layer| {
        std.debug.print("  layer {d}: layer_scale={d}\n", .{ layer.index, layer.layer_scale });
    }
    if (vector.diagnostics.transferred) std.debug.print("  warning: transferred vector (derived elsewhere)\n", .{});
    if (vector.diagnostics.content_hash_mismatch) std.debug.print("  warning: glp.content_sha256 mismatch\n", .{});
}

const PairSums = struct {
    allocator: std.mem.Allocator,
    width: usize,
    num_layers: usize,
    pos: []f64,
    neg: []f64,
    pos_count: usize = 0,
    neg_count: usize = 0,

    fn init(allocator: std.mem.Allocator, num_layers: usize, width: usize) !PairSums {
        const pos = try allocator.alloc(f64, num_layers * width);
        errdefer allocator.free(pos);
        const neg = try allocator.alloc(f64, num_layers * width);
        errdefer allocator.free(neg);
        @memset(pos, 0);
        @memset(neg, 0);
        return .{ .allocator = allocator, .width = width, .num_layers = num_layers, .pos = pos, .neg = neg };
    }

    fn deinit(self: *PairSums) void {
        self.allocator.free(self.pos);
        self.allocator.free(self.neg);
    }

    fn add(self: *PairSums, negative: bool, capture: *const glp.capture.Capture) !void {
        if (capture.num_layers != self.num_layers or capture.width != self.width) return error.InconsistentCapture;
        const sums = if (negative) self.neg else self.pos;
        for (sums, capture.rows) |*sum, value| sum.* += value;
        if (negative) self.neg_count += 1 else self.pos_count += 1;
    }
};

fn derive(allocator: std.mem.Allocator, io: std.Io, args: anytype) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, args.positional.acts, .{ .iterate = true });
    defer dir.close(io);

    var sums: ?PairSums = null;
    defer if (sums) |*s| s.deinit();

    var iterator = dir.iterate();
    var files: usize = 0;
    while (try iterator.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".zmlh")) continue;
        const negative = std.mem.startsWith(u8, entry.name, "neg-");
        const positive = std.mem.startsWith(u8, entry.name, "pos-");
        if (!negative and !positive) {
            log.warn("skipping {s}: expected a pos-/neg- prefix", .{entry.name});
            continue;
        }
        const path = try std.fs.path.join(allocator, &.{ args.positional.acts, entry.name });
        defer allocator.free(path);
        var capture = try glp.capture.Capture.read(allocator, io, path);
        defer capture.deinit();
        if (sums == null) sums = try PairSums.init(allocator, capture.num_layers, capture.width);
        try sums.?.add(negative, &capture);
        files += 1;
    }
    if (files == 0) return error.NoCaptures;
    const pair = &sums.?;
    if (pair.pos_count == 0 or pair.neg_count == 0) return error.NeedBothClasses;

    const selected = try parseLayers(allocator, args.layers, pair.num_layers);
    defer allocator.free(selected);

    var layers: std.ArrayList(glp.spec.Layer) = .empty;
    defer layers.deinit(allocator);
    var directions: std.ArrayList([]f32) = .empty;
    defer {
        for (directions.items) |d| allocator.free(d);
        directions.deinit(allocator);
    }

    for (0..pair.num_layers) |layer_index| {
        if (!selected[layer_index]) continue;
        const direction = try allocator.alloc(f32, pair.width);
        errdefer allocator.free(direction);
        var norm: f64 = 0;
        for (0..pair.width) |i| {
            const mean = pair.pos[layer_index * pair.width + i] / @as(f64, @floatFromInt(pair.pos_count)) -
                pair.neg[layer_index * pair.width + i] / @as(f64, @floatFromInt(pair.neg_count));
            direction[i] = @floatCast(mean);
            norm += mean * mean;
        }
        norm = std.math.sqrt(norm);
        if (norm < 1e-6) {
            allocator.free(direction);
            continue;
        }
        for (direction) |*value| value.* = @floatCast(@as(f64, value.*) / norm);
        try directions.append(allocator, direction);
        try layers.append(allocator, .{ .index = @intCast(layer_index), .directions = direction });
    }
    if (layers.items.len == 0) return error.NoDirections;

    const bytes = try glp.spec.write(allocator, .{
        .layers = layers.items,
        .rank = 1,
        .width = pair.width,
        .alpha_default = args.alpha,
        .method = "difference-of-means",
        .contrast = args.contrast,
        .base_model = .{
            .name = args.base_model,
            .version = args.base_revision,
        },
    });
    defer allocator.free(bytes);
    try writeFile(io, args.out, bytes);
    log.info("wrote {s}: {d} layers, width {d}, {d} pos / {d} neg captures", .{
        args.out,
        layers.items.len,
        pair.width,
        pair.pos_count,
        pair.neg_count,
    });
}

fn smoke(allocator: std.mem.Allocator, io: std.Io, args: anytype) !void {
    if (args.rank == 0 or args.width < args.rank) return error.BadRank;
    const selected = try parseLayers(allocator, args.layers, 24);
    defer allocator.free(selected);

    var layers: std.ArrayList(glp.spec.Layer) = .empty;
    defer layers.deinit(allocator);
    var directions: std.ArrayList([]f32) = .empty;
    defer {
        for (directions.items) |d| allocator.free(d);
        directions.deinit(allocator);
    }

    for (0..24) |layer_index| {
        if (!selected[layer_index]) continue;
        const values = try allocator.alloc(f32, args.rank * args.width);
        @memset(values, 0);
        for (0..args.rank) |j| values[j * args.width + j] = 1.0;
        try directions.append(allocator, values);
        try layers.append(allocator, .{ .index = @intCast(layer_index), .directions = values });
    }
    const bytes = try glp.spec.write(allocator, .{
        .layers = layers.items,
        .rank = args.rank,
        .width = args.width,
        .alpha_default = args.alpha,
        .method = "smoke-basis",
        .contrast = "none",
    });
    defer allocator.free(bytes);
    try writeFile(io, args.out, bytes);
    log.info("wrote {s}: {d} layers, width {d}, rank {d}", .{ args.out, layers.items.len, args.width, args.rank });
}

/// `null` selects layers `1..num_layers-1` (layer 0 is producer-gated per GLP.md);
/// otherwise a comma list of `N` or `A-B` ranges.
fn parseLayers(allocator: std.mem.Allocator, text: ?[]const u8, num_layers: usize) ![]bool {
    const selected = try allocator.alloc(bool, num_layers);
    @memset(selected, text == null);
    if (text == null and num_layers > 0) selected[0] = false;
    const spec_text = text orelse return selected;

    var it = std.mem.splitScalar(u8, spec_text, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t");
        if (trimmed.len == 0) continue;
        if (std.mem.indexOfScalar(u8, trimmed, '-')) |dash| {
            const first = try std.fmt.parseInt(usize, trimmed[0..dash], 10);
            const last = try std.fmt.parseInt(usize, trimmed[dash + 1 ..], 10);
            if (first > last or last >= num_layers) return error.BadLayerRange;
            @memset(selected[first .. last + 1], true);
        } else {
            const index = try std.fmt.parseInt(usize, trimmed, 10);
            if (index >= num_layers) return error.BadLayerRange;
            selected[index] = true;
        }
    }
    return selected;
}
