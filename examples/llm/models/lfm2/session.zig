const std = @import("std");

const zml = @import("zml");

const inference = @import("inference.zig");
const model = @import("model.zig");

pub const Session = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    compiled_model: *inference.CompiledModel,
    prefill: inference.KernelRunner,
    decode: inference.KernelRunner,
    prefill_glp: ?zml.glp.Runtime,
    decode_glp: ?zml.glp.Runtime,
    capture: ?*zml.glp.capture.Capture,
    config: model.Config,
    seqlen: u32,
    cache_buffers: zml.Bufferized(model.Cache),
    rng_buf: zml.Bufferized(zml.Tensor.Rng),
    generated_token_slice: zml.Slice,
    think_start: ?u32,
    think_end: ?u32,
    tokenizer: zml.tokenizer.Tokenizer,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        tokenizer: zml.tokenizer.Tokenizer,
        compiled_model: *inference.CompiledModel,
        model_buffers: *model.Buffers,
    ) !Session {
        const seed: u128 = @intCast(std.Io.Clock.now(.real, io).toNanoseconds());
        var cache_buffers = try compiled_model.params.cache.initBuffers(allocator, io, platform);
        errdefer model.Cache.unloadBuffers(&cache_buffers);
        var rng_buf = try zml.Tensor.Rng.init().initBuffer(io, platform, seed);
        errdefer zml.Tensor.Rng.deinitBuffer(&rng_buf);
        const generated_token_slice = try zml.Slice.alloc(allocator, zml.Shape.init(.{ .batch = 1, .seq = 1 }, .u32));
        errdefer generated_token_slice.free(allocator);

        var prefill = try inference.KernelRunner.init(allocator, &compiled_model.prefill, compiled_model.loaded_model.inner, model_buffers);
        errdefer prefill.deinit(allocator);
        const decode = try inference.KernelRunner.init(allocator, &compiled_model.decode, compiled_model.loaded_model.inner, model_buffers);

        const config = compiled_model.loaded_model.parsed_config.value();
        var prefill_glp: ?zml.glp.Runtime = null;
        var decode_glp: ?zml.glp.Runtime = null;
        if (compiled_model.steering) |vector| {
            prefill_glp = try zml.glp.Runtime.init(
                allocator,
                io,
                platform,
                &compiled_model.prefill.glp.?,
                vector,
                null,
                config.num_hidden_layers,
            );
            decode_glp = try zml.glp.Runtime.init(
                allocator,
                io,
                platform,
                &compiled_model.decode.glp.?,
                vector,
                null,
                config.num_hidden_layers,
            );
        }
        errdefer if (prefill_glp) |*glp| glp.deinit();
        errdefer if (decode_glp) |*glp| glp.deinit();

        return .{
            .allocator = allocator,
            .io = io,
            .platform = platform,
            .compiled_model = compiled_model,
            .prefill = prefill,
            .decode = decode,
            .prefill_glp = prefill_glp,
            .decode_glp = decode_glp,
            .capture = compiled_model.capture,
            .tokenizer = tokenizer,
            .config = config,
            .seqlen = compiled_model.params.seqlen,
            .cache_buffers = cache_buffers,
            .rng_buf = rng_buf,
            .generated_token_slice = generated_token_slice,
            .think_start = tokenizer.tokenId("<think>") orelse unreachable,
            .think_end = tokenizer.tokenId("</think>") orelse unreachable,
        };
    }

    pub fn deinit(self: *Session) void {
        self.prefill.deinit(self.allocator);
        self.decode.deinit(self.allocator);
        if (self.prefill_glp) |*glp| glp.deinit();
        if (self.decode_glp) |*glp| glp.deinit();
        model.Cache.unloadBuffers(&self.cache_buffers);
        zml.Tensor.Rng.deinitBuffer(&self.rng_buf);
        self.generated_token_slice.free(self.allocator);
    }

    pub fn tokenizePrompt(self: *const Session, allocator: std.mem.Allocator, prompt: []const u8) ![]const u32 {
        return self.tokenizePromptWithPrefix(allocator, prompt, "");
    }

    /// ChatML tokenization of one user turn, optionally followed by an
    /// assistant prefix (used to capture or continue a chosen response style).
    pub fn tokenizePromptWithPrefix(
        self: *const Session,
        allocator: std.mem.Allocator,
        prompt: []const u8,
        prefix: []const u8,
    ) ![]const u32 {
        var encoder = try self.tokenizer.encoder();
        defer encoder.deinit();

        const im_start = self.tokenizer.tokenId("<|im_start|>") orelse return error.NoSuchToken;
        const im_end = self.tokenizer.tokenId("<|im_end|>") orelse return error.NoSuchToken;

        var tokens: std.ArrayList(u32) = try .initCapacity(allocator, prompt.len);
        const newline_tokens = try encoder.encodeAlloc(allocator, "\n");
        defer allocator.free(newline_tokens);
        try tokens.appendSlice(allocator, &.{ self.config.bos_token_id, im_start });
        const user_tokens = try encoder.encodeAlloc(allocator, "user\n");
        defer allocator.free(user_tokens);
        try tokens.appendSlice(allocator, user_tokens);
        const prompt_tokens = try encoder.encodeAlloc(allocator, prompt);
        defer allocator.free(prompt_tokens);
        try tokens.appendSlice(allocator, prompt_tokens);
        try tokens.appendSlice(allocator, &.{im_end});
        try tokens.appendSlice(allocator, newline_tokens);
        try tokens.appendSlice(allocator, &.{im_start});
        const assistant_tokens = try encoder.encodeAlloc(allocator, "assistant\n");
        defer allocator.free(assistant_tokens);
        try tokens.appendSlice(allocator, assistant_tokens);
        if (prefix.len != 0) {
            const prefix_tokens = try encoder.encodeAlloc(allocator, prefix);
            defer allocator.free(prefix_tokens);
            try tokens.appendSlice(allocator, prefix_tokens);
        }
        return tokens.toOwnedSlice(allocator);
    }

    pub fn tokenizeTurn(self: *const Session, allocator: std.mem.Allocator, prompt: []const u8) ![]const u32 {
        var encoder = try self.tokenizer.encoder();
        defer encoder.deinit();

        const im_start = self.tokenizer.tokenId("<|im_start|>") orelse return error.NoSuchToken;
        const im_end = self.tokenizer.tokenId("<|im_end|>") orelse return error.NoSuchToken;

        var tokens: std.ArrayList(u32) = try .initCapacity(allocator, prompt.len);
        const newline_tokens = try encoder.encodeAlloc(allocator, "\n");
        defer allocator.free(newline_tokens);
        try tokens.appendSlice(allocator, &.{im_end});
        try tokens.appendSlice(allocator, newline_tokens);
        try tokens.appendSlice(allocator, &.{im_start});
        const user_tokens = try encoder.encodeAlloc(allocator, "user\n");
        defer allocator.free(user_tokens);
        try tokens.appendSlice(allocator, user_tokens);
        const prompt_tokens = try encoder.encodeAlloc(allocator, prompt);
        defer allocator.free(prompt_tokens);
        try tokens.appendSlice(allocator, prompt_tokens);
        try tokens.appendSlice(allocator, &.{im_end});
        try tokens.appendSlice(allocator, newline_tokens);
        try tokens.appendSlice(allocator, &.{im_start});
        const assistant_tokens = try encoder.encodeAlloc(allocator, "assistant\n");
        defer allocator.free(assistant_tokens);
        try tokens.appendSlice(allocator, assistant_tokens);
        return tokens.toOwnedSlice(allocator);
    }

    /// Last sampled token (the value `runPrefill`/`runDecode` wrote into the
    /// generated-token slice). Debug helper for recompute decoding.
    pub fn nextToken(self: *const Session) u32 {
        return self.generated_token_slice.items(u32)[0];
    }

    pub fn eosToken(self: *const Session) u32 {
        return self.config.eos_token_id;
    }

    pub fn runPrefill(self: *Session, all_tokens: []const u32) !void {
        const prefill_start: std.Io.Timestamp = .now(self.io, .awake);
        const tokens_slice: zml.Slice = try .alloc(self.allocator, .init(.{ .batch = 1, .seq = self.seqlen }, .u32));
        defer tokens_slice.free(self.allocator);
        const tokens = tokens_slice.items(u32);
        @memset(tokens, self.config.pad_token_id);
        @memcpy(tokens[0..all_tokens.len], all_tokens);

        var tokens_buf: zml.Buffer = try .fromSlice(self.io, self.platform, tokens_slice);
        defer tokens_buf.deinit();

        const token_pos_slice: zml.Slice = .init(zml.Shape.init(.{ .batch = 1 }, .u32), std.mem.sliceAsBytes(&[_]u32{0}));
        var tokens_pos_buf: zml.Buffer = try .fromSlice(self.io, self.platform, token_pos_slice);
        defer tokens_pos_buf.deinit();

        const active_length_slice: zml.Slice = .init(zml.Shape.init(.{}, .u32), std.mem.sliceAsBytes(&[_]u32{@intCast(all_tokens.len)}));
        var active_length_buf: zml.Buffer = try .fromSlice(self.io, self.platform, active_length_slice);
        defer active_length_buf.deinit();

        const params = self.compiled_model.params;
        var attention_metadata_buffers: zml.Bufferized(zml.attention.Metadata) = switch (params.attention_metadata) {
            .stablehlo => try params.attention_metadata.initBuffer(self.io, self.platform),
            .flash_attention => |metadata| .{ .flash_attention = switch (metadata) {
                .metal => .{ .metal = .{ .num_tokens = try .scalar(self.io, self.platform, all_tokens.len, .u32) } },
                else => try metadata.initBuffer(self.io, self.platform),
            } },
        };
        defer zml.attention.Metadata.deinitBuffer(&attention_metadata_buffers);

        var conv_cache_index_buffer: zml.Buffer = try .scalar(self.io, self.platform, 0, .u32);
        defer conv_cache_index_buffer.deinit();
        var kv_cache_index_buffer: zml.Buffer = try .scalar(self.io, self.platform, 0, .u32);
        defer kv_cache_index_buffer.deinit();

        if (self.capture) |capture_| capture_.complete = false;
        var next_token_buf: zml.Buffer = undefined;
        inference.run(self.allocator, &self.prefill, .{
            .io = self.io,
            .tokens_buf = &tokens_buf,
            .next_token_buf = &next_token_buf,
            .tokens_pos_buf = &tokens_pos_buf,
            .active_length_buf = &active_length_buf,
            .rng_buf = &self.rng_buf,
            .cache_buffers = &self.cache_buffers,
            .attention_metadata_buffers = attention_metadata_buffers,
        }, &conv_cache_index_buffer, &kv_cache_index_buffer, if (self.prefill_glp) |*glp| glp else null, self.capture);
        if (self.capture) |capture_| {
            if (!capture_.disabled) capture_.complete = true;
        }

        defer next_token_buf.deinit();
        try next_token_buf.toSlice(self.io, self.generated_token_slice);
        const took = prefill_start.untilNow(self.io, .awake);
        const seconds = @as(f64, @floatFromInt(took.nanoseconds)) / std.time.ns_per_s;
        std.log.info("prefill {d} tokens in {d:.2}s ({d:.1} tok/s)", .{ all_tokens.len, seconds, @as(f64, @floatFromInt(all_tokens.len)) / seconds });
    }

    pub fn runDecode(self: *Session, all_tokens: *std.ArrayList(u32), stdout: *std.Io.Writer, step_limit: ?usize) !void {
        var decoder = try self.tokenizer.decoder();
        defer decoder.deinit();

        var current_token_buffer: zml.Buffer = try .fromSlice(self.io, self.platform, self.generated_token_slice);
        defer current_token_buffer.deinit();

        const active_length_slice: zml.Slice = .init(zml.Shape.init(.{}, .u32), std.mem.sliceAsBytes(&[_]u32{1}));
        var active_length_buf: zml.Buffer = try .fromSlice(self.io, self.platform, active_length_slice);
        defer active_length_buf.deinit();

        const out_tokens_buffer: []u8 = try self.allocator.alloc(u8, 1024);
        defer self.allocator.free(out_tokens_buffer);

        const params = self.compiled_model.params;
        var attention_metadata_buffers = try params.attention_metadata.initBuffer(self.io, self.platform);
        defer zml.attention.Metadata.deinitBuffer(&attention_metadata_buffers);

        var conv_cache_index_buffer: zml.Buffer = try .scalar(self.io, self.platform, 0, .u32);
        defer conv_cache_index_buffer.deinit();
        var kv_cache_index_buffer: zml.Buffer = try .scalar(self.io, self.platform, 0, .u32);
        defer kv_cache_index_buffer.deinit();

        var steps: usize = 0;
        generation: while (true) {
            if (step_limit) |limit| if (steps >= limit) break :generation;
            const token_id = self.generated_token_slice.items(u32)[0];

            if (token_id == self.config.eos_token_id) break :generation;

            const token = try decoder.feedOne(token_id, out_tokens_buffer);
            if (self.think_start) |think_start| if (token_id == think_start) {
                try stdout.writeAll("\x1b[2m");
            };
            try stdout.writeAll(token);
            if (self.think_end) |think_end| if (token_id == think_end) {
                try stdout.writeAll("\x1b[0m");
            };
            try stdout.flush();

            try all_tokens.append(self.allocator, token_id);
            if (all_tokens.items.len >= self.seqlen) break :generation;

            const token_pos_slice: zml.Slice = .init(zml.Shape.init(.{ .batch = 1 }, .u32), std.mem.sliceAsBytes(&[_]u32{@intCast(all_tokens.items.len - 1)}));
            var token_pos_buffer: zml.Buffer = try .fromSlice(self.io, self.platform, token_pos_slice);
            defer token_pos_buffer.deinit();

            if (self.capture) |capture_| capture_.complete = false;
            inference.run(self.allocator, &self.decode, .{
                .io = self.io,
                .tokens_buf = &current_token_buffer,
                .next_token_buf = &current_token_buffer,
                .tokens_pos_buf = &token_pos_buffer,
                .active_length_buf = &active_length_buf,
                .rng_buf = &self.rng_buf,
                .cache_buffers = &self.cache_buffers,
                .attention_metadata_buffers = attention_metadata_buffers,
            }, &conv_cache_index_buffer, &kv_cache_index_buffer, if (self.decode_glp) |*glp| glp else null, self.capture);
            if (self.capture) |capture_| {
                if (!capture_.disabled) capture_.complete = true;
            }

            try current_token_buffer.toSlice(self.io, self.generated_token_slice);
            steps += 1;
        }

        try stdout.writeAll(try decoder.finalize(out_tokens_buffer));
        try stdout.flush();
    }
};
