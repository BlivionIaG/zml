//! GLP (GGUF Layer Projection) vector reader and writer.
//!
//! A GLP vector is a control-vector GGUF carrying per-layer F32 directions and
//! a `glp.mode` that says how they apply. This module implements the projective
//! operation (`h -= alpha * (h . d) d`) and refuses everything it cannot apply
//! exactly: additive files, unknown modes, foreign hook points, unknown spec
//! versions, and rank-k bases that are not actually orthonormal.
//!
//! Format: https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md

const std = @import("std");

const gguf = @import("gguf.zig");

pub const mode_key = "glp.mode";
pub const spec_version_key = "glp.spec_version";
pub const alpha_default_key = "glp.alpha_default";
pub const rank_key = "glp.rank";
pub const orthonormal_key = "glp.orthonormal";
pub const dir_scales_key = "glp.dir_scales";
pub const layer_scales_key = "glp.layer_scales";
pub const hook_point_key = "glp.hook_point";
pub const derived_at_key = "glp.derived_at";
pub const content_sha256_key = "glp.content_sha256";
pub const layer_ids_key = "glp.layer_ids_zero_based";

/// The only hook this reader applies at: the accumulated residual stream after
/// a decoder layer's writes are folded in.
pub const hook_point = "residual_stream_post_layer";

/// Highest `glp.spec_version` whose semantics this reader implements.
/// Version 3 changes the apply site (hc fold) and requires arming the attention
/// writer as well; refusing is the conforming behaviour for a reader that
/// cannot do that.
pub const max_spec_version = 2;

pub const minimum_orthonormality_tolerance: f64 = 1e-3;

pub const Error = error{
    UnsupportedMode,
    HookMismatch,
    UnsupportedSpecVersion,
    RankRequiresVersion2,
    BadDirectionName,
    NoDirections,
    BadDirectionShape,
    NonFiniteDirection,
    ZeroDirection,
    InconsistentWidth,
    PartialSubspace,
    RankMismatch,
    NotOrthonormal,
    BadScales,
    BadLayerIds,
    LayerIdsMismatch,
    LayerOutOfRange,
    WidthMismatch,
    MalformedContainer,
    OutOfMemory,
};

pub const Limits = struct {
    /// Model hidden size; directions must match it exactly.
    hidden_size: ?usize = null,
    /// Number of decoder layers; `direction.N` must be < this.
    num_layers: ?usize = null,
};

/// Non-fatal observations about a vector.
pub const Diagnostics = struct {
    /// `glp.derived_at` names a different site than the one applied at.
    transferred: bool = false,
    /// `glp.content_sha256` was present and did not match the payload.
    content_hash_mismatch: bool = false,
};

pub const Layer = struct {
    index: u32,
    /// `rank * width` values, direction-major: `directions[j * width + i]`.
    directions: []f32,
    /// `glp.layer_scales` multiplier for this layer.
    layer_scale: f32 = 1.0,
};

pub const Vector = struct {
    arena: std.heap.ArenaAllocator,
    layers: []const Layer,
    rank: u8,
    width: usize,
    alpha_default: f32,
    dir_scales: []const f32,
    spec_version: u32,
    mode: []const u8,
    derived_at: ?[]const u8,
    diagnostics: Diagnostics,

    pub fn deinit(self: *Vector) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn layer(self: *const Vector, index: u32) ?*const Layer {
        var lo: usize = 0;
        var hi: usize = self.layers.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const candidate = self.layers[mid].index;
            if (candidate == index) return &self.layers[mid];
            if (candidate < index) lo = mid + 1 else hi = mid;
        }
        return null;
    }

    /// `alpha_{L,j} = alpha_default * dir_scales[j] * layer_scales[L]`.
    /// `override` replaces `alpha_default` only; the file's layer scales still
    /// apply, matching the serving runtimes' `--alpha` behaviour.
    pub fn alphas(self: *const Vector, l: *const Layer, override: ?f32, out: []f32) void {
        std.debug.assert(out.len == self.rank);
        const base = (override orelse self.alpha_default) * l.layer_scale;
        for (out, self.dir_scales) |*a, scale| a.* = base * scale;
    }
};

fn parseScaledList(allocator: std.mem.Allocator, text: []const u8, rank: usize) Error![]f32 {
    const scales = allocator.alloc(f32, rank) catch return error.OutOfMemory;
    @memset(scales, 1.0);
    var it = std.mem.splitScalar(u8, text, ',');
    var count: usize = 0;
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t");
        if (trimmed.len == 0) continue;
        if (count >= rank) return error.BadScales;
        scales[count] = std.fmt.parseFloat(f32, trimmed) catch return error.BadScales;
        if (!std.math.isFinite(scales[count])) return error.BadScales;
        count += 1;
    }
    if (count != rank) return error.BadScales;
    return scales;
}

const DirectionRef = struct {
    layer: u32,
    j: u32,
    info: gguf.TensorInfo,
};

fn directionName(name: []const u8) Error!DirectionRef {
    const prefix = "direction.";
    if (!std.mem.startsWith(u8, name, prefix)) return error.BadDirectionName;
    const rest = name[prefix.len..];
    var layer_id: u32 = 0;
    var j: u32 = 0;
    var parts = std.mem.splitScalar(u8, rest, '.');
    const layer_str = parts.next() orelse return error.BadDirectionName;
    layer_id = std.fmt.parseInt(u32, layer_str, 10) catch return error.BadDirectionName;
    if (parts.next()) |j_str| {
        j = std.fmt.parseInt(u32, j_str, 10) catch return error.BadDirectionName;
        if (j == 0 or parts.next() != null) return error.BadDirectionName;
    } else {
        j = 0;
    }
    return .{ .layer = layer_id, .j = j, .info = undefined };
}

/// Parse and validate a GLP vector from GGUF bytes.
///
/// The returned vector owns its parsed direction arrays and metadata and can
/// outlive the caller's byte buffer.
pub fn parse(parent_allocator: std.mem.Allocator, bytes: []const u8, limits: Limits) Error!Vector {
    const file = gguf.parse(parent_allocator, bytes) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.MalformedContainer,
    };
    defer file.deinit(parent_allocator);

    var arena: std.heap.ArenaAllocator = .init(parent_allocator);
    errdefer arena.deinit();
    const allocator = arena.allocator();

    // Reader rule 1: absence of `glp.mode` means `add`, which this reader
    // deliberately does not implement (project only, fail closed).
    const mode = file.metadataString(mode_key) orelse return error.UnsupportedMode;
    if (!std.mem.eql(u8, mode, "project")) return error.UnsupportedMode;

    const file_hook = file.metadataString(hook_point_key) orelse return error.HookMismatch;
    if (!std.mem.eql(u8, file_hook, hook_point)) return error.HookMismatch;

    const spec_version: u32 = std.math.cast(u32, file.metadataUInt(spec_version_key) orelse return error.UnsupportedSpecVersion) orelse return error.UnsupportedSpecVersion;
    if (spec_version == 0 or spec_version > max_spec_version) return error.UnsupportedSpecVersion;

    var diagnostics: Diagnostics = .{};
    const derived_at: ?[]const u8 = if (file.metadataString(derived_at_key)) |site| b: {
        diagnostics.transferred = !std.mem.eql(u8, site, hook_point);
        break :b allocator.dupe(u8, site) catch return error.OutOfMemory;
    } else null;

    const rank_u64 = if (file.find(rank_key) != null)
        file.metadataUInt(rank_key) orelse return error.RankMismatch
    else
        1;
    const rank: u8 = std.math.cast(u8, rank_u64) orelse return error.RankMismatch;
    if (rank == 0) return error.RankMismatch;
    const has_scales = file.find(dir_scales_key) != null or file.find(layer_scales_key) != null;
    if (spec_version == 1 and (rank > 1 or has_scales)) return error.RankRequiresVersion2;

    // Gather direction tensors. Non-`direction.*` tensors are ignored: GLP
    // files carry only directions today, and an unknown extra tensor cannot
    // change the apply.
    var refs: std.ArrayList(DirectionRef) = .empty;
    defer refs.deinit(parent_allocator);
    for (file.tensors) |info| {
        if (!std.mem.startsWith(u8, info.name, "direction.")) continue;
        var ref = directionName(info.name) catch return error.BadDirectionName;
        if (info.n_dims != 1) return error.BadDirectionShape;
        const tensor_width: usize = @intCast(info.dims[0]);
        if (tensor_width == 0) return error.BadDirectionShape;
        if (limits.hidden_size) |hidden| {
            if (tensor_width != hidden) return error.WidthMismatch;
        }
        if (limits.num_layers) |num| {
            if (ref.layer >= num) return error.LayerOutOfRange;
        }
        ref.info = info;
        refs.append(parent_allocator, ref) catch return error.OutOfMemory;
    }
    if (refs.items.len == 0) return error.NoDirections;

    // Sort by (layer, direction index) and check the basis is complete.
    std.mem.sort(DirectionRef, refs.items, {}, struct {
        fn lessThan(_: void, a: DirectionRef, b: DirectionRef) bool {
            return if (a.layer == b.layer) a.j < b.j else a.layer < b.layer;
        }
    }.lessThan);

    var num_layers_found: usize = 0;
    for (refs.items, 0..) |ref, i| {
        if (i == 0 or refs.items[i - 1].layer != ref.layer) num_layers_found += 1;
    }
    const layers = allocator.alloc(Layer, num_layers_found) catch return error.OutOfMemory;
    var width: usize = 0;
    var li: usize = 0;
    var i: usize = 0;
    while (i < refs.items.len) {
        const layer_id = refs.items[i].layer;
        if (refs.items[i].j != 0) return error.PartialSubspace;
        var count: usize = 0;
        while (i + count < refs.items.len and refs.items[i + count].layer == layer_id) : (count += 1) {
            if (refs.items[i + count].j != count) return error.PartialSubspace;
        }
        if (count != rank) return error.RankMismatch;
        for (0..count) |j| {
            const tensor_width: usize = @intCast(refs.items[i + j].info.dims[0]);
            if (width == 0) width = tensor_width else if (tensor_width != width) return error.InconsistentWidth;
        }
        const layer_values = allocator.alloc(f32, count * width) catch return error.OutOfMemory;
        for (0..count) |j| {
            const raw = file.tensorData(refs.items[i + j].info);
            const dst = layer_values[j * width ..][0..width];
            var any = false;
            for (dst, 0..) |*v, k| {
                const val: f32 = @bitCast(std.mem.readInt(u32, raw[4 * k ..][0..4], .little));
                if (!std.math.isFinite(val)) return error.NonFiniteDirection;
                any = any or val != 0;
                v.* = val;
            }
            if (!any) return error.ZeroDirection;
        }
        layers[li] = .{ .index = layer_id, .directions = layer_values };
        li += 1;
        i += count;
    }
    std.debug.assert(li == layers.len);

    if (rank > 1) {
        const declared = file.metadataBool(orthonormal_key) orelse false;
        if (!declared) return error.NotOrthonormal;
        verifyOrthonormal(layers, rank, width) catch |e| return e;
    }

    const dir_scales = if (file.find(dir_scales_key) != null) b: {
        const text = file.metadataString(dir_scales_key) orelse return error.BadScales;
        break :b try parseScaledList(allocator, text, rank);
    } else b: {
        const ones = allocator.alloc(f32, rank) catch return error.OutOfMemory;
        @memset(ones, 1.0);
        break :b ones;
    };

    if (file.find(layer_scales_key) != null) {
        const text = file.metadataString(layer_scales_key) orelse return error.BadScales;
        var it = std.mem.splitScalar(u8, text, ',');
        while (it.next()) |part| {
            const trimmed = std.mem.trim(u8, part, " \t");
            if (trimmed.len == 0) continue;
            const colon = std.mem.indexOfScalar(u8, trimmed, ':') orelse return error.BadScales;
            const id = std.fmt.parseInt(u32, trimmed[0..colon], 10) catch return error.BadScales;
            const scale = std.fmt.parseFloat(f32, trimmed[colon + 1 ..]) catch return error.BadScales;
            if (!std.math.isFinite(scale)) return error.BadScales;
            for (layers) |*l| {
                if (l.index == id) l.layer_scale = scale;
            }
        }
    }

    if (file.find(layer_ids_key) != null) {
        const text = file.metadataString(layer_ids_key) orelse return error.BadLayerIds;
        var declared = std.ArrayList(u32).empty;
        defer declared.deinit(parent_allocator);
        var it = std.mem.splitScalar(u8, text, ',');
        while (it.next()) |part| {
            const trimmed = std.mem.trim(u8, part, " \t");
            if (trimmed.len == 0) continue;
            declared.append(parent_allocator, std.fmt.parseInt(u32, trimmed, 10) catch return error.BadLayerIds) catch return error.OutOfMemory;
        }
        std.mem.sort(u32, declared.items, {}, std.sort.asc(u32));
        if (declared.items.len != layers.len) return error.LayerIdsMismatch;
        for (declared.items, layers) |want, l| {
            if (want != l.index) return error.LayerIdsMismatch;
        }
    }

    if (file.metadataString(content_sha256_key)) |expected| {
        diagnostics.content_hash_mismatch = !contentHashMatches(file, expected);
    }

    const alpha_default: f32 = if (file.find(alpha_default_key) != null) b: {
        const a = file.metadataFloat(alpha_default_key) orelse return error.BadScales;
        const cast: f32 = @floatCast(a);
        if (!std.math.isFinite(cast)) return error.BadScales;
        break :b cast;
    } else 1.0;

    return .{
        .arena = arena,
        .layers = layers,
        .rank = rank,
        .width = width,
        .alpha_default = alpha_default,
        .dir_scales = dir_scales,
        .spec_version = spec_version,
        .mode = "project",
        .derived_at = derived_at,
        .diagnostics = diagnostics,
    };
}

fn verifyOrthonormal(layers: []const Layer, rank: u8, width: usize) Error!void {
    const k: usize = rank;
    for (layers) |l| {
        for (0..k) |a| {
            for (0..k) |b| {
                var dot: f64 = 0;
                const da = l.directions[a * width ..][0..width];
                const db = l.directions[b * width ..][0..width];
                for (da, db) |x, y| dot += @as(f64, x) * @as(f64, y);
                const expected: f64 = if (a == b) 1.0 else 0.0;
                if (@abs(dot - expected) > minimum_orthonormality_tolerance) return error.NotOrthonormal;
            }
        }
    }
}

fn contentHashMatches(file: gguf.File, expected: []const u8) bool {
    if (expected.len != 64) return false;
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    for (file.tensors) |info| hasher.update(file.tensorData(info));
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const hex = std.fmt.bytesToHex(digest, .lower);
    return std.ascii.eqlIgnoreCase(&hex, expected);
}

pub const BaseModel = struct {
    name: ?[]const u8 = null,
    organization: ?[]const u8 = null,
    version: ?[]const u8 = null,
    repo_url: ?[]const u8 = null,
};

pub const WriteOptions = struct {
    layers: []const Layer,
    rank: u8,
    width: usize,
    alpha_default: f32 = 1.0,
    hook: []const u8 = hook_point,
    derived_at: ?[]const u8 = null,
    created: ?[]const u8 = null,
    method: ?[]const u8 = null,
    contrast: ?[]const u8 = null,
    base_model: BaseModel = .{},
};

/// Serialize a projective GLP vector. Always writes `glp.mode=project`,
/// `glp.spec_version` 1 for rank 1 and 2 for subspaces/scales, and the
/// content hash over the tensor payloads.
pub fn write(allocator: std.mem.Allocator, opts: WriteOptions) ![]u8 {
    std.debug.assert(opts.layers.len > 0);
    std.debug.assert(opts.rank > 0);
    std.debug.assert(opts.width > 0);

    const needs_v2 = opts.rank > 1;
    const spec_version: u32 = if (needs_v2) 2 else 1;

    var tensors: std.ArrayList(gguf.WriteTensor) = .empty;
    defer {
        for (tensors.items) |t| allocator.free(t.name);
        tensors.deinit(allocator);
    }
    var layer_ids: std.ArrayList(u8) = .empty;
    defer layer_ids.deinit(allocator);

    const shape = [_]u64{opts.width};
    var id_buf: [16]u8 = undefined;
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    for (opts.layers) |l| {
        std.debug.assert(l.directions.len == opts.rank * opts.width);
        for (0..opts.rank) |j| {
            const bytes = std.mem.sliceAsBytes(l.directions[j * opts.width ..][0..opts.width]);
            hasher.update(bytes);
            const name = if (j == 0)
                try std.fmt.allocPrint(allocator, "direction.{d}", .{l.index})
            else
                try std.fmt.allocPrint(allocator, "direction.{d}.{d}", .{ l.index, j });
            errdefer allocator.free(name);
            try tensors.append(allocator, .{ .name = name, .shape = &shape, .data = bytes });
        }
        if (layer_ids.items.len != 0) try layer_ids.append(allocator, ',');
        const id_text = try std.fmt.bufPrint(&id_buf, "{d}", .{l.index});
        try layer_ids.appendSlice(allocator, id_text);
    }

    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const hex = std.fmt.bytesToHex(digest, .lower);

    var kvs: std.ArrayList(gguf.KV) = .empty;
    defer kvs.deinit(allocator);

    try kvs.append(allocator, .{ .key = "general.alignment", .value = .{ .u32 = gguf.default_alignment } });
    try kvs.append(allocator, .{ .key = mode_key, .value = .{ .string = "project" } });
    try kvs.append(allocator, .{ .key = spec_version_key, .value = .{ .u32 = spec_version } });
    try kvs.append(allocator, .{ .key = hook_point_key, .value = .{ .string = opts.hook } });
    try kvs.append(allocator, .{ .key = alpha_default_key, .value = .{ .f32 = opts.alpha_default } });
    try kvs.append(allocator, .{ .key = rank_key, .value = .{ .u32 = opts.rank } });
    if (opts.rank > 1) try kvs.append(allocator, .{ .key = orthonormal_key, .value = .{ .boolean = true } });
    try kvs.append(allocator, .{ .key = layer_ids_key, .value = .{ .string = layer_ids.items } });
    try kvs.append(allocator, .{ .key = content_sha256_key, .value = .{ .string = &hex } });
    if (opts.derived_at) |v| try kvs.append(allocator, .{ .key = derived_at_key, .value = .{ .string = v } });
    if (opts.created) |v| try kvs.append(allocator, .{ .key = "glp.created", .value = .{ .string = v } });
    if (opts.method) |v| try kvs.append(allocator, .{ .key = "glp.method", .value = .{ .string = v } });
    if (opts.contrast) |v| try kvs.append(allocator, .{ .key = "glp.contrast", .value = .{ .string = v } });
    if (opts.base_model.name) |v| try kvs.append(allocator, .{ .key = "general.base_model.0.name", .value = .{ .string = v } });
    if (opts.base_model.organization) |v| try kvs.append(allocator, .{ .key = "general.base_model.0.organization", .value = .{ .string = v } });
    if (opts.base_model.version) |v| try kvs.append(allocator, .{ .key = "general.base_model.0.version", .value = .{ .string = v } });
    if (opts.base_model.repo_url) |v| try kvs.append(allocator, .{ .key = "general.base_model.0.repo_url", .value = .{ .string = v } });
    try kvs.append(allocator, .{ .key = "general.description", .value = .{ .string = "GLP projective steering vector" } });

    return gguf.write(allocator, kvs.items, tensors.items, gguf.default_alignment);
}

const testing = std.testing;

fn layer(index: u32, values: []const f32) Layer {
    return .{ .index = index, .directions = @constCast(values) };
}

test "rank-1 roundtrip" {
    const allocator = testing.allocator;
    const d0 = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    const d1 = [_]f32{ 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    const bytes = try write(allocator, .{
        .layers = &.{ layer(2, &d0), layer(5, &d1) },
        .rank = 1,
        .width = 8,
        .alpha_default = 3.5,
        .base_model = .{ .name = "test/model", .version = "deadbeef" },
    });
    defer allocator.free(bytes);

    var vec = try parse(allocator, bytes, .{ .hidden_size = 8, .num_layers = 6 });
    defer vec.deinit();

    try testing.expectEqual(@as(u8, 1), vec.rank);
    try testing.expectEqual(@as(usize, 8), vec.width);
    try testing.expectEqual(@as(f32, 3.5), vec.alpha_default);
    try testing.expectEqual(@as(usize, 2), vec.layers.len);
    try testing.expect(vec.layer(2) != null);
    try testing.expect(vec.layer(3) == null);
    try testing.expectEqualSlices(f32, &d1, vec.layer(5).?.directions);

    var alphas: [1]f32 = undefined;
    vec.alphas(vec.layer(5).?, null, &alphas);
    try testing.expectEqual(@as(f32, 3.5), alphas[0]);
    vec.alphas(vec.layer(5).?, 2.0, &alphas);
    try testing.expectEqual(@as(f32, 2.0), alphas[0]);
    try testing.expect(vec.diagnostics.content_hash_mismatch == false);
}

test "rank-2 orthonormal basis roundtrip" {
    const allocator = testing.allocator;
    const d = [_]f32{
        std.math.sqrt1_2,  std.math.sqrt1_2, 0, 0,
        -std.math.sqrt1_2, std.math.sqrt1_2, 0, 0,
    };
    const bytes = try write(allocator, .{ .layers = &.{layer(1, &d)}, .rank = 2, .width = 4 });
    defer allocator.free(bytes);

    var vec = try parse(allocator, bytes, .{ .hidden_size = 4, .num_layers = 2 });
    defer vec.deinit();
    try testing.expectEqual(@as(u8, 2), vec.rank);
    try testing.expectEqual(@as(u32, 2), vec.spec_version);
    var alphas: [2]f32 = undefined;
    vec.alphas(vec.layer(1).?, null, &alphas);
    try testing.expectEqual(@as(f32, 1.0), alphas[0]);
    try testing.expectEqual(@as(f32, 1.0), alphas[1]);
}

test "refuses additive and missing modes" {
    const allocator = testing.allocator;
    const d = [_]f32{1.0};
    for ([_][]const u8{ "add", "additive", "" }) |mode| {
        const bytes = try writeTestFile(allocator, &.{
            .{ .key = mode_key, .value = .{ .string = mode } },
            .{ .key = hook_point_key, .value = .{ .string = hook_point } },
        }, &.{.{ .name = "direction.1", .data = &d }});
        defer allocator.free(bytes);
        try testing.expectError(Error.UnsupportedMode, parse(allocator, bytes, .{}));
    }

    const no_mode = try writeTestFile(allocator, &.{
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
    }, &.{.{ .name = "direction.1", .data = &d }});
    defer allocator.free(no_mode);
    try testing.expectError(Error.UnsupportedMode, parse(allocator, no_mode, .{}));
}

test "refuses a file without spec_version" {
    const allocator = testing.allocator;
    const d = [_]f32{1.0};
    const tensors = [_]gguf.WriteTensor{.{ .name = "direction.1", .shape = &.{d.len}, .data = std.mem.sliceAsBytes(&d) }};
    const bytes = try gguf.write(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
    }, &tensors, gguf.default_alignment);
    defer allocator.free(bytes);
    try testing.expectError(Error.UnsupportedSpecVersion, parse(allocator, bytes, .{}));
}

fn writeTestFile(
    allocator: std.mem.Allocator,
    kvs: []const gguf.KV,
    tensors: []const struct { name: []const u8, data: []const f32 },
) ![]u8 {
    var list: std.ArrayList(gguf.WriteTensor) = .empty;
    defer list.deinit(allocator);
    const shapes = try allocator.alloc([1]usize, tensors.len);
    defer allocator.free(shapes);
    for (tensors, 0..) |t, i| {
        shapes[i] = .{t.data.len};
        try list.append(allocator, .{ .name = t.name, .shape = &shapes[i], .data = std.mem.sliceAsBytes(t.data) });
    }
    var all: std.ArrayList(gguf.KV) = .empty;
    defer all.deinit(allocator);
    var has_version = false;
    for (kvs) |kv| {
        has_version = has_version or std.mem.eql(u8, kv.key, spec_version_key);
        try all.append(allocator, kv);
    }
    if (!has_version) try all.append(allocator, .{ .key = spec_version_key, .value = .{ .u32 = 1 } });
    return gguf.write(allocator, all.items, list.items, gguf.default_alignment);
}

test "refuses foreign hook and spec v3" {
    const allocator = testing.allocator;
    const d = [_]f32{1.0};
    const bad_hook = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = "ffn_out_pre_residual" } },
    }, &.{.{ .name = "direction.1", .data = &d }});
    defer allocator.free(bad_hook);
    try testing.expectError(Error.HookMismatch, parse(allocator, bad_hook, .{}));

    const v3 = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
        .{ .key = spec_version_key, .value = .{ .u32 = 3 } },
    }, &.{.{ .name = "direction.1", .data = &d }});
    defer allocator.free(v3);
    try testing.expectError(Error.UnsupportedSpecVersion, parse(allocator, v3, .{}));
}

test "refuses rank-2 without orthonormal flag or with skewed basis" {
    const allocator = testing.allocator;
    const d = [_]f32{ 1.0, 0.0, 1.0, 0.0 }; // both directions are x
    const no_flag = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
        .{ .key = spec_version_key, .value = .{ .u32 = 2 } },
        .{ .key = rank_key, .value = .{ .u32 = 2 } },
    }, &.{ .{ .name = "direction.1", .data = d[0..2] }, .{ .name = "direction.1.1", .data = d[2..4] } });
    defer allocator.free(no_flag);
    try testing.expectError(Error.NotOrthonormal, parse(allocator, no_flag, .{}));

    const flagged = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
        .{ .key = spec_version_key, .value = .{ .u32 = 2 } },
        .{ .key = rank_key, .value = .{ .u32 = 2 } },
        .{ .key = orthonormal_key, .value = .{ .boolean = true } },
    }, &.{ .{ .name = "direction.1", .data = d[0..2] }, .{ .name = "direction.1.1", .data = d[2..4] } });
    defer allocator.free(flagged);
    try testing.expectError(Error.NotOrthonormal, parse(allocator, flagged, .{}));
}

test "refuses partial subspace, layer gaps and width mismatch" {
    const allocator = testing.allocator;
    const d = [_]f32{ 1.0, 0.0, 0.0, 1.0 };
    const partial = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
        .{ .key = spec_version_key, .value = .{ .u32 = 2 } },
        .{ .key = rank_key, .value = .{ .u32 = 2 } },
        .{ .key = orthonormal_key, .value = .{ .boolean = true } },
    }, &.{.{ .name = "direction.1.1", .data = d[0..2] }});
    defer allocator.free(partial);
    try testing.expectError(Error.PartialSubspace, parse(allocator, partial, .{}));

    const wide = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
    }, &.{.{ .name = "direction.9", .data = d[0..2] }});
    defer allocator.free(wide);
    try testing.expectError(Error.LayerOutOfRange, parse(allocator, wide, .{ .num_layers = 4 }));
    try testing.expectError(Error.WidthMismatch, parse(allocator, wide, .{ .hidden_size = 8 }));
}

test "direction.0 is accepted at the residual hook" {
    const allocator = testing.allocator;
    const d = [_]f32{1.0};
    const bytes = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
    }, &.{.{ .name = "direction.0", .data = &d }});
    defer allocator.free(bytes);
    var vec = try parse(allocator, bytes, .{});
    defer vec.deinit();
    try testing.expect(vec.layer(0) != null);
}

test "dir and layer scales compose" {
    const allocator = testing.allocator;
    const d = [_]f32{ 1.0, 0.0, 0.0, 1.0 };
    const bytes = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
        .{ .key = spec_version_key, .value = .{ .u32 = 2 } },
        .{ .key = rank_key, .value = .{ .u32 = 2 } },
        .{ .key = orthonormal_key, .value = .{ .boolean = true } },
        .{ .key = alpha_default_key, .value = .{ .f32 = 2.0 } },
        .{ .key = dir_scales_key, .value = .{ .string = "1.0,0.5" } },
        .{ .key = layer_scales_key, .value = .{ .string = "3:4.0" } },
    }, &.{ .{ .name = "direction.3", .data = d[0..2] }, .{ .name = "direction.3.1", .data = d[2..4] } });
    defer allocator.free(bytes);

    var vec = try parse(allocator, bytes, .{});
    defer vec.deinit();
    var alphas: [2]f32 = undefined;
    vec.alphas(vec.layer(3).?, null, &alphas);
    try testing.expectEqual(@as(f32, 8.0), alphas[0]);
    try testing.expectEqual(@as(f32, 4.0), alphas[1]);
}

test "layer id list mismatch is rejected" {
    const allocator = testing.allocator;
    const d = [_]f32{1.0};
    const bytes = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
        .{ .key = layer_ids_key, .value = .{ .string = "2" } },
    }, &.{.{ .name = "direction.1", .data = &d }});
    defer allocator.free(bytes);
    try testing.expectError(Error.LayerIdsMismatch, parse(allocator, bytes, .{}));
}

test "content hash mismatch is diagnostic only" {
    const allocator = testing.allocator;
    const d = [_]f32{1.0};
    const bytes = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
        .{ .key = content_sha256_key, .value = .{ .string = "0000000000000000000000000000000000000000000000000000000000000000" } },
    }, &.{.{ .name = "direction.1", .data = &d }});
    defer allocator.free(bytes);
    var vec = try parse(allocator, bytes, .{});
    defer vec.deinit();
    try testing.expect(vec.diagnostics.content_hash_mismatch);
}

test "malformed direction name is rejected" {
    const allocator = testing.allocator;
    const d = [_]f32{1.0};
    for ([_][]const u8{ "direction.", "direction.x", "direction.1.0", "direction.1.x", "direction.1.2.3" }) |name| {
        const bytes = try writeTestFile(allocator, &.{
            .{ .key = mode_key, .value = .{ .string = "project" } },
            .{ .key = hook_point_key, .value = .{ .string = hook_point } },
        }, &.{.{ .name = name, .data = &d }});
        defer allocator.free(bytes);
        try testing.expectError(Error.BadDirectionName, parse(allocator, bytes, .{}));
    }
}

test "rejects cross-layer width mismatch, wrong-typed metadata, and v1 scales" {
    const allocator = testing.allocator;
    const d2 = [_]f32{ 1.0, 0.0 };
    const d3 = [_]f32{ 1.0, 0.0, 0.0 };

    const bad_width = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
    }, &.{ .{ .name = "direction.1", .data = &d2 }, .{ .name = "direction.2", .data = &d3 } });
    defer allocator.free(bad_width);
    try testing.expectError(Error.InconsistentWidth, parse(allocator, bad_width, .{}));

    const bad_rank_type = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
        .{ .key = rank_key, .value = .{ .string = "1" } },
    }, &.{.{ .name = "direction.1", .data = &d2 }});
    defer allocator.free(bad_rank_type);
    try testing.expectError(Error.RankMismatch, parse(allocator, bad_rank_type, .{}));

    const bad_scales_type = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
        .{ .key = spec_version_key, .value = .{ .u32 = 2 } },
        .{ .key = dir_scales_key, .value = .{ .f32 = 1.0 } },
    }, &.{.{ .name = "direction.1", .data = &d2 }});
    defer allocator.free(bad_scales_type);
    try testing.expectError(Error.BadScales, parse(allocator, bad_scales_type, .{}));

    const bad_alpha_type = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
        .{ .key = alpha_default_key, .value = .{ .string = "1.0" } },
    }, &.{.{ .name = "direction.1", .data = &d2 }});
    defer allocator.free(bad_alpha_type);
    try testing.expectError(Error.BadScales, parse(allocator, bad_alpha_type, .{}));

    const v1_scales = try writeTestFile(allocator, &.{
        .{ .key = mode_key, .value = .{ .string = "project" } },
        .{ .key = hook_point_key, .value = .{ .string = hook_point } },
        .{ .key = dir_scales_key, .value = .{ .string = "1.0" } },
    }, &.{.{ .name = "direction.1", .data = &d2 }});
    defer allocator.free(v1_scales);
    try testing.expectError(Error.RankRequiresVersion2, parse(allocator, v1_scales, .{}));
}
