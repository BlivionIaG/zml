//! Activation captures used to derive GLP vectors.
//!
//! A capture is one residual-stream row (the last prompt token) per decoder
//! layer, written as a small little-endian binary so a paired-prompt run can
//! be turned into a difference-of-means direction without keeping the model
//! around.

const std = @import("std");
const zml = @import("zml/core");

pub const magic = "ZMLH";
pub const version: u32 = 1;
pub const header_size = magic.len + 4 + 4 + 4;

pub const Capture = struct {
    allocator: std.mem.Allocator,
    num_layers: usize,
    width: usize,
    rows: []f32,
    /// Set when a host read failed; the capture must not be written.
    disabled: bool = false,
    /// Set once a full prefill has filled every layer row.
    complete: bool = false,

    pub fn init(allocator: std.mem.Allocator, num_layers: usize, width: usize) !Capture {
        const rows = try allocator.alloc(f32, num_layers * width);
        @memset(rows, 0);
        return .{ .allocator = allocator, .num_layers = num_layers, .width = width, .rows = rows };
    }

    pub fn deinit(self: *Capture) void {
        self.allocator.free(self.rows);
    }

    /// Read `row` of `hidden` (`{ .batch = 1, .seq, .d }`) into this capture's
    /// slot for `layer_index`. A failed host read disables the capture instead
    /// of aborting generation.
    pub fn recordLayer(self: *Capture, io: std.Io, layer_index: usize, hidden: zml.Buffer, row: usize) void {
        if (self.disabled) return;
        const shape = hidden.shape();
        const width: usize = @intCast(shape.dim(.d));
        const dtype = shape.dtype();
        const element_size: usize = @intCast(dtype.sizeOf());
        if (width != self.width or layer_index >= self.num_layers or row >= @as(usize, @intCast(shape.dim(.seq))) or !dtype.isFloat()) {
            self.disabled = true;
            return;
        }
        const slice = hidden.toSliceAlloc(self.allocator, io) catch |e| {
            std.log.warn("glp capture: {s}", .{@errorName(e)});
            self.disabled = true;
            return;
        };
        defer slice.free(self.allocator);

        const offset = row * width * element_size;
        if (slice.bytes.len < offset + width * element_size) {
            self.disabled = true;
            return;
        }
        for (0..width) |i| {
            const bytes = slice.bytes[offset + i * element_size ..];
            const value: f32 = switch (dtype) {
                .f32 => @bitCast(std.mem.readInt(u32, bytes[0..4], .little)),
                .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, bytes[0..2], .little)) << 16),
                .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[0..2], .little)))),
                else => {
                    self.disabled = true;
                    return;
                },
            };
            self.rows[layer_index * width + i] = value;
        }
    }

    pub fn toBytes(self: *const Capture, allocator: std.mem.Allocator) ![]u8 {
        const out = try allocator.alloc(u8, header_size + self.rows.len * 4);
        @memcpy(out[0..magic.len], magic);
        std.mem.writeInt(u32, out[magic.len..][0..4], version, .little);
        std.mem.writeInt(u32, out[magic.len + 4 ..][0..4], @intCast(self.num_layers), .little);
        std.mem.writeInt(u32, out[magic.len + 8 ..][0..4], @intCast(self.width), .little);
        for (self.rows, 0..) |value, i| {
            std.mem.writeInt(u32, out[header_size + i * 4 ..][0..4], @bitCast(value), .little);
        }
        return out;
    }

    pub fn fromBytes(allocator: std.mem.Allocator, bytes: []const u8) !Capture {
        if (bytes.len < header_size) return error.Truncated;
        if (!std.mem.eql(u8, bytes[0..magic.len], magic)) return error.BadMagic;
        if (std.mem.readInt(u32, bytes[magic.len..][0..4], .little) != version) return error.BadVersion;
        const num_layers: usize = @intCast(std.mem.readInt(u32, bytes[magic.len + 4 ..][0..4], .little));
        const width: usize = @intCast(std.mem.readInt(u32, bytes[magic.len + 8 ..][0..4], .little));
        const elem_count = std.math.mul(usize, num_layers, width) catch return error.Truncated;
        const payload_bytes = std.math.mul(usize, elem_count, 4) catch return error.Truncated;
        const total_bytes = std.math.add(usize, header_size, payload_bytes) catch return error.Truncated;
        if (bytes.len < total_bytes) return error.Truncated;
        const capture = try init(allocator, num_layers, width);
        for (capture.rows, 0..) |*value, i| {
            value.* = @bitCast(std.mem.readInt(u32, bytes[header_size + i * 4 ..][0..4], .little));
        }
        return capture;
    }

    pub fn write(self: *const Capture, io: std.Io, path: []const u8) !void {
        const bytes = try self.toBytes(self.allocator);
        defer self.allocator.free(bytes);
        var file = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer file.close(io);
        var writer = file.writer(io, &.{});
        try writer.interface.writeAll(bytes);
        try writer.interface.flush();
    }

    pub fn read(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Capture {
        var file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const length = try file.length(io);
        var buffer: [4096]u8 = undefined;
        var reader = file.reader(io, &buffer);
        const bytes = try reader.interface.readAlloc(allocator, length);
        defer allocator.free(bytes);
        return fromBytes(allocator, bytes);
    }
};

const testing = std.testing;

test "capture roundtrip" {
    const allocator = testing.allocator;
    var capture = try Capture.init(allocator, 3, 2);
    defer capture.deinit();
    const rows = [_]f32{ 1, 2, 3, 4, 5, -6 };
    @memcpy(capture.rows, &rows);

    const bytes = try capture.toBytes(allocator);
    defer allocator.free(bytes);
    var decoded = try Capture.fromBytes(allocator, bytes);
    defer decoded.deinit();
    try testing.expectEqual(3, decoded.num_layers);
    try testing.expectEqual(2, decoded.width);
    try testing.expectEqualSlices(f32, &rows, decoded.rows);
}

test "capture rejects truncation and bad magic" {
    const allocator = testing.allocator;
    const bytes = try allocator.dupe(u8, "ZMLH\x01\x00\x00\x00");
    defer allocator.free(bytes);
    try testing.expectError(error.Truncated, Capture.fromBytes(allocator, bytes));
    const wrong = try allocator.dupe(u8, "NOPE\x01\x00\x00\x00\x01\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00");
    defer allocator.free(wrong);
    try testing.expectError(error.BadMagic, Capture.fromBytes(allocator, wrong));
}
