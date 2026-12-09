//! Minimal GGUF v3 reader and writer, scoped to what GLP vectors need:
//! metadata scalars/strings and unquantized F32 tensor payloads.
//!
//! Deliberately dependency-free (std only). Quantized ggml types are rejected
//! by the reader: a GLP file is a spec-defined container of F32 directions, not
//! a model file.

const std = @import("std");

pub const magic: u32 = 0x46554747; // "GGUF", little endian
pub const version: u32 = 3;
pub const default_alignment: u64 = 32;

pub const Error = error{
    BadMagic,
    UnsupportedVersion,
    Truncated,
    BadAlignment,
    TensorNotF32,
    TensorOutOfBounds,
    TooManyDims,
    OverlongString,
    Overflow,
};

pub const Type = enum(u32) {
    u8 = 0,
    i8 = 1,
    u16 = 2,
    i16 = 3,
    u32 = 4,
    i32 = 5,
    f32 = 6,
    boolean = 7,
    string = 8,
    array = 9,
    u64 = 10,
    i64 = 11,
    f64 = 12,
    _,

    fn size(self: Type) Error!usize {
        return switch (self) {
            .u8, .i8, .boolean => 1,
            .u16, .i16 => 2,
            .u32, .i32, .f32 => 4,
            .u64, .i64, .f64 => 8,
            .string, .array => 0, // variable; callers handle them explicitly
            _ => error.Truncated,
        };
    }
};

pub const Array = struct {
    elem_type: Type,
    raw: []const u8,
};

pub const Value = union(Type) {
    u8: u8,
    i8: i8,
    u16: u16,
    i16: i16,
    u32: u32,
    i32: i32,
    f32: f32,
    boolean: bool,
    string: []const u8,
    array: Array,
    u64: u64,
    i64: i64,
    f64: f64,
};

pub const KV = struct {
    key: []const u8,
    value: Value,
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u8,
    dims: [4]u64,
    ggml_type: u32,
    offset: u64,

    pub fn checkedCount(self: TensorInfo) Error!u64 {
        var n: u64 = 1;
        for (self.dims[0..self.n_dims]) |d| n = std.math.mul(u64, n, d) catch return error.Overflow;
        return n;
    }
};

pub const File = struct {
    metadata: []const KV,
    tensors: []const TensorInfo,
    data: []const u8,

    pub fn deinit(self: *const File, allocator: std.mem.Allocator) void {
        allocator.free(self.metadata);
        allocator.free(self.tensors);
    }

    pub fn metadataString(self: *const File, key: []const u8) ?[]const u8 {
        const kv = self.find(key) orelse return null;
        return switch (kv.value) {
            .string => |s| s,
            else => null,
        };
    }

    pub fn metadataUInt(self: *const File, key: []const u8) ?u64 {
        const kv = self.find(key) orelse return null;
        return switch (kv.value) {
            .u8 => |v| v,
            .u16 => |v| v,
            .u32 => |v| v,
            .u64 => |v| v,
            .i8 => |v| if (v >= 0) @intCast(v) else null,
            .i16 => |v| if (v >= 0) @intCast(v) else null,
            .i32 => |v| if (v >= 0) @intCast(v) else null,
            .i64 => |v| if (v >= 0) @intCast(v) else null,
            else => null,
        };
    }

    pub fn metadataFloat(self: *const File, key: []const u8) ?f64 {
        const kv = self.find(key) orelse return null;
        return switch (kv.value) {
            .f32 => |v| v,
            .f64 => |v| v,
            else => null,
        };
    }

    pub fn metadataBool(self: *const File, key: []const u8) ?bool {
        const kv = self.find(key) orelse return null;
        return switch (kv.value) {
            .boolean => |v| v,
            else => null,
        };
    }

    pub fn find(self: *const File, key: []const u8) ?*const KV {
        for (self.metadata) |*kv| {
            if (std.mem.eql(u8, kv.key, key)) return kv;
        }
        return null;
    }

    /// Tensor payload as stored, still validated to be F32 and in bounds.
    pub fn tensorData(self: *const File, info: TensorInfo) []const u8 {
        const start: usize = @intCast(info.offset);
        const len: usize = @intCast((info.checkedCount() catch unreachable) * @sizeOf(f32));
        return self.data[start .. start + len];
    }

    /// Copy the payload out as f32 values. Copies rather than aliasing so the
    /// result does not depend on the input slice's alignment.
    pub fn tensorF32(self: *const File, allocator: std.mem.Allocator, info: TensorInfo) ![]f32 {
        const raw = self.tensorData(info);
        const values = try allocator.alloc(f32, raw.len / @sizeOf(f32));
        for (values, 0..) |*v, i| {
            v.* = @bitCast(std.mem.readInt(u32, raw[4 * i ..][0..4], .little));
        }
        return values;
    }
};

const Cursor = struct {
    bytes: []const u8,
    pos: usize = 0,

    fn remaining(self: Cursor) usize {
        return self.bytes.len - self.pos;
    }

    fn take(self: *Cursor, n: usize) Error![]const u8 {
        if (self.remaining() < n) return error.Truncated;
        const out = self.bytes[self.pos..][0..n];
        self.pos += n;
        return out;
    }

    fn readInt(self: *Cursor, comptime T: type) Error!T {
        const raw = try self.take(@sizeOf(T));
        return std.mem.readInt(T, raw[0..@sizeOf(T)], .little);
    }

    fn readType(self: *Cursor) Error!Type {
        return @fromBackingInt(try self.readInt(u32));
    }

    fn string(self: *Cursor) Error![]const u8 {
        const len = try self.readInt(u64);
        if (len > std.math.maxInt(u32)) return error.OverlongString;
        return self.take(@intCast(len));
    }
};

fn skipArray(cur: *Cursor) Error!Type {
    const elem_type = try cur.readType();
    const count = try cur.readInt(u64);
    if (elem_type != .string and elem_type != .array) {
        const elem_size = try elem_type.size();
        const byte_len = std.math.mul(u64, count, elem_size) catch return error.Overflow;
        const len = std.math.cast(usize, byte_len) orelse return error.Truncated;
        _ = try cur.take(len);
        return elem_type;
    }
    var i: u64 = 0;
    while (i < count) : (i += 1) try skipValue(cur, elem_type);
    return elem_type;
}

fn skipValue(cur: *Cursor, value_type: Type) Error!void {
    switch (value_type) {
        .string => _ = try cur.string(),
        .array => _ = try skipArray(cur),
        else => _ = try cur.take(try value_type.size()),
    }
}

fn readValue(cur: *Cursor, value_type: Type) Error!Value {
    return switch (value_type) {
        .u8 => .{ .u8 = try cur.readInt(u8) },
        .i8 => .{ .i8 = try cur.readInt(i8) },
        .boolean => .{ .boolean = (try cur.readInt(u8)) != 0 },
        .u16 => .{ .u16 = try cur.readInt(u16) },
        .i16 => .{ .i16 = try cur.readInt(i16) },
        .u32 => .{ .u32 = try cur.readInt(u32) },
        .i32 => .{ .i32 = try cur.readInt(i32) },
        .f32 => .{ .f32 = @bitCast(try cur.readInt(u32)) },
        .u64 => .{ .u64 = try cur.readInt(u64) },
        .i64 => .{ .i64 = try cur.readInt(i64) },
        .f64 => .{ .f64 = @bitCast(try cur.readInt(u64)) },
        .string => .{ .string = try cur.string() },
        .array => b: {
            const start = cur.pos;
            const elem_type = try skipArray(cur);
            break :b .{ .array = .{ .elem_type = elem_type, .raw = cur.bytes[start..cur.pos] } };
        },
        _ => error.Truncated,
    };
}

/// Parse a GGUF v3 file. Metadata and tensor names/dims borrow from `bytes`.
pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) (Error || error{OutOfMemory})!File {
    var cur: Cursor = .{ .bytes = bytes };

    if (try cur.readInt(u32) != magic) return error.BadMagic;
    if (try cur.readInt(u32) != version) return error.UnsupportedVersion;

    const n_tensors = try cur.readInt(u64);
    const n_kv = try cur.readInt(u64);
    if (n_tensors > std.math.maxInt(u32) or n_kv > std.math.maxInt(u32)) return error.Overflow;
    // Minimum encoded byte size: 8-byte key len + 4-byte type per KV (12 bytes),
    // 8-byte name len + 4-byte n_dims + 4-byte type + 8-byte offset per tensor (24 bytes).
    if (n_kv > cur.remaining() / 12) return error.Truncated;
    if (n_tensors > cur.remaining() / 24) return error.Truncated;

    const metadata = try allocator.alloc(KV, @intCast(n_kv));
    errdefer allocator.free(metadata);
    for (metadata) |*kv| {
        const key = try cur.string();
        const vt = try cur.readType();
        kv.* = .{ .key = key, .value = try readValue(&cur, vt) };
    }

    var alignment: u64 = default_alignment;
    for (metadata) |kv| {
        if (!std.mem.eql(u8, kv.key, "general.alignment")) continue;
        alignment = switch (kv.value) {
            .u32 => |v| v,
            .u64 => |v| v,
            else => alignment,
        };
    }
    if (alignment == 0 or !std.math.isPowerOfTwo(alignment) or alignment > std.math.maxInt(u32)) return error.BadAlignment;

    if (n_tensors > cur.remaining() / 24) return error.Truncated;
    const tensors = try allocator.alloc(TensorInfo, @intCast(n_tensors));
    errdefer allocator.free(tensors);
    for (tensors) |*info| {
        const name = try cur.string();
        const n_dims_u32 = try cur.readInt(u32);
        if (n_dims_u32 > 4) return error.TooManyDims;
        var dims: [4]u64 = @splat(1);
        for (dims[0..n_dims_u32]) |*d| d.* = try cur.readInt(u64);
        const ggml_type = try cur.readInt(u32);
        const offset = try cur.readInt(u64);
        info.* = .{
            .name = name,
            .n_dims = @intCast(n_dims_u32),
            .dims = dims,
            .ggml_type = ggml_type,
            .offset = offset,
        };
    }

    // Tensor data starts at the first `alignment`-aligned byte after the
    // header. Offsets are relative to that point.
    const align_usize: usize = @intCast(alignment);
    const mask = align_usize - 1;
    const data_start = std.math.add(usize, cur.pos, mask) catch return error.Truncated;
    const aligned_start = data_start & ~mask;
    if (aligned_start > bytes.len) return error.Truncated;
    const data_len = bytes.len - aligned_start;

    for (tensors) |info| {
        if (info.ggml_type != 0) return error.TensorNotF32;
        const elem_count = try info.checkedCount();
        const byte_len_u64 = std.math.mul(u64, elem_count, @sizeOf(f32)) catch return error.Overflow;
        const byte_len = std.math.cast(usize, byte_len_u64) orelse return error.Overflow;
        const start = std.math.cast(usize, info.offset) orelse return error.TensorOutOfBounds;
        const end = std.math.add(usize, start, byte_len) catch return error.TensorOutOfBounds;
        if (end > data_len) return error.TensorOutOfBounds;
    }

    return .{
        .metadata = metadata,
        .tensors = tensors,
        .data = bytes[aligned_start..],
    };
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

pub const WriteTensor = struct {
    name: []const u8,
    shape: []const u64,
    /// Raw little-endian f32 values.
    data: []const u8,
};

fn writeString(out: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    try writeInt(u64, out, allocator, s.len);
    try out.appendSlice(allocator, s);
}

fn writeInt(comptime T: type, out: *std.ArrayList(u8), allocator: std.mem.Allocator, value: T) !void {
    var raw: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &raw, value, .little);
    try out.appendSlice(allocator, &raw);
}

fn writeValue(out: *std.ArrayList(u8), allocator: std.mem.Allocator, value: Value) !void {
    switch (value) {
        .u8 => |v| try out.append(allocator, v),
        .i8 => |v| try out.append(allocator, @bitCast(v)),
        .boolean => |v| try out.append(allocator, @intFromBool(v)),
        .u16 => |v| try writeInt(u16, out, allocator, v),
        .i16 => |v| try writeInt(i16, out, allocator, v),
        .u32 => |v| try writeInt(u32, out, allocator, v),
        .i32 => |v| try writeInt(i32, out, allocator, v),
        .f32 => |v| try writeInt(u32, out, allocator, @bitCast(v)),
        .u64 => |v| try writeInt(u64, out, allocator, v),
        .i64 => |v| try writeInt(i64, out, allocator, v),
        .f64 => |v| try writeInt(u64, out, allocator, @bitCast(v)),
        .string => |s| try writeString(out, allocator, s),
        .array => return error.UnsupportedValue,
    }
}

/// Serialize a GGUF v3 container. Tensor payloads must already be f32 LE.
/// Returns memory owned by `allocator`.
pub fn write(
    allocator: std.mem.Allocator,
    kvs: []const KV,
    tensors: []const WriteTensor,
    alignment: u64,
) ![]u8 {
    std.debug.assert(alignment != 0 and std.math.isPowerOfTwo(alignment));

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try writeInt(u32, &out, allocator, magic);
    try writeInt(u32, &out, allocator, version);
    try writeInt(u64, &out, allocator, tensors.len);
    try writeInt(u64, &out, allocator, kvs.len);

    for (kvs) |kv| {
        try writeString(&out, allocator, kv.key);
        try writeInt(u32, &out, allocator, @backingInt(std.meta.activeTag(kv.value)));
        try writeValue(&out, allocator, kv.value);
    }

    // Tensor infos, with per-tensor aligned offsets into the data section.
    var offsets = try allocator.alloc(u64, tensors.len);
    defer allocator.free(offsets);
    var data_len: u64 = 0;
    for (tensors, 0..) |t, i| {
        const padded = std.mem.alignForward(u64, data_len, alignment);
        offsets[i] = padded;
        data_len = padded + t.data.len;
    }

    for (tensors, offsets) |t, offset| {
        try writeString(&out, allocator, t.name);
        try writeInt(u32, &out, allocator, @as(u32, @intCast(t.shape.len)));
        for (t.shape) |dim| try writeInt(u64, &out, allocator, dim);
        try writeInt(u32, &out, allocator, 0); // F32
        try writeInt(u64, &out, allocator, offset);
    }

    const data_start = std.mem.alignForward(usize, out.items.len, @intCast(alignment));
    try out.resize(allocator, data_start);

    for (tensors, offsets) |t, offset| {
        const want = data_start + @as(usize, @intCast(offset));
        if (out.items.len < want) try out.resize(allocator, want);
        try out.appendSlice(allocator, t.data);
    }

    return out.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn expectF32Equal(expected: []const f32, actual: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |e, a| try std.testing.expectEqual(e, a);
}

test "roundtrip metadata and tensors" {
    const allocator = std.testing.allocator;

    const a = [_]f32{ 0.5, -1.25, 3.0, 0.0 };
    const b = [_]f32{ 1.0, 2.0 };
    const kvs = [_]KV{
        .{ .key = "glp.mode", .value = .{ .string = "project" } },
        .{ .key = "glp.spec_version", .value = .{ .u32 = 2 } },
        .{ .key = "glp.alpha_default", .value = .{ .f32 = 4.0 } },
        .{ .key = "glp.orthonormal", .value = .{ .boolean = true } },
        .{ .key = "general.alignment", .value = .{ .u32 = 32 } },
    };
    const tensors = [_]WriteTensor{
        .{ .name = "direction.3", .shape = &.{4}, .data = std.mem.sliceAsBytes(&a) },
        .{ .name = "direction.5.1", .shape = &.{2}, .data = std.mem.sliceAsBytes(&b) },
    };

    const bytes = try write(allocator, &kvs, &tensors, 32);
    defer allocator.free(bytes);

    const file = try parse(allocator, bytes);
    defer file.deinit(allocator);

    try std.testing.expectEqual(@as(u64, 2), file.tensors.len);
    try std.testing.expectEqualStrings("project", file.metadataString("glp.mode").?);
    try std.testing.expectEqual(@as(u64, 2), file.metadataUInt("glp.spec_version").?);
    try std.testing.expectEqual(@as(f64, 4.0), file.metadataFloat("glp.alpha_default").?);
    try std.testing.expectEqual(true, file.metadataBool("glp.orthonormal").?);

    const a_got = try file.tensorF32(allocator, file.tensors[0]);
    defer allocator.free(a_got);
    const b_got = try file.tensorF32(allocator, file.tensors[1]);
    defer allocator.free(b_got);
    try expectF32Equal(&a, a_got);
    try expectF32Equal(&b, b_got);
}

test "rejects wrong magic and version" {
    const allocator = std.testing.allocator;
    const bytes = try write(allocator, &.{}, &.{}, 32);
    defer allocator.free(bytes);

    const bad_magic = try allocator.dupe(u8, bytes);
    defer allocator.free(bad_magic);
    bad_magic[0] = 'X';
    try std.testing.expectError(error.BadMagic, parse(allocator, bad_magic));

    const bad_version = try allocator.dupe(u8, bytes);
    defer allocator.free(bad_version);
    std.mem.writeInt(u32, bad_version[4..8], 2, .little);
    try std.testing.expectError(error.UnsupportedVersion, parse(allocator, bad_version));
}

test "rejects truncated file" {
    const allocator = std.testing.allocator;
    const a = [_]f32{1.0};
    const bytes = try write(allocator, &.{}, &.{.{ .name = "direction.1", .shape = &.{1}, .data = std.mem.sliceAsBytes(&a) }}, 32);
    defer allocator.free(bytes);

    try std.testing.expectError(error.Truncated, parse(allocator, bytes[0..12]));
    try std.testing.expectError(error.TensorOutOfBounds, parse(allocator, bytes[0 .. bytes.len - 2]));
}

test "rejects quantized tensor payload" {
    const allocator = std.testing.allocator;
    const a = [_]f32{1.0};
    const bytes = try write(allocator, &.{}, &.{.{ .name = "direction.1", .shape = &.{1}, .data = std.mem.sliceAsBytes(&a) }}, 32);
    defer allocator.free(bytes);

    var patched = try allocator.dupe(u8, bytes);
    defer allocator.free(patched);
    const type_pos = std.mem.indexOf(u8, patched, "direction.1").? + "direction.1".len + 4 + 8;
    std.mem.writeInt(u32, patched[type_pos..][0..4], 2, .little);
    try std.testing.expectError(error.TensorNotF32, parse(allocator, patched));
}

test "rejects huge header counts and overflowing tensor offsets" {
    const allocator = std.testing.allocator;
    const a = [_]f32{1.0};
    const bytes = try write(allocator, &.{}, &.{.{ .name = "direction.1", .shape = &.{1}, .data = std.mem.sliceAsBytes(&a) }}, 32);
    defer allocator.free(bytes);

    const huge_kv = try allocator.dupe(u8, bytes);
    defer allocator.free(huge_kv);
    std.mem.writeInt(u64, huge_kv[16..24], 1_000_000, .little);
    try std.testing.expectError(error.Truncated, parse(allocator, huge_kv));

    const huge_offset = try allocator.dupe(u8, bytes);
    defer allocator.free(huge_offset);
    const offset_pos = std.mem.indexOf(u8, huge_offset, "direction.1").? + "direction.1".len + 4 + 8 + 4;
    std.mem.writeInt(u64, huge_offset[offset_pos..][0..8], std.math.maxInt(u64), .little);
    try std.testing.expectError(error.TensorOutOfBounds, parse(allocator, huge_offset));
}
