const std = @import("std");

const c = @import("c");
const zml = @import("zml");

const models = @import("models.zig");

const log = std.log.scoped(.llm);

pub const prompt_prefix: [:0]const u8 = "> ";
pub const history_file_path: [:0]const u8 = ".llm_chat_history";

pub fn initHistory() void {
    _ = c.linenoiseHistorySetMaxLen(1_000);
    _ = c.linenoiseHistoryLoad(history_file_path.ptr);
}

pub fn rememberPrompt(line: [*:0]const u8) void {
    if (line[0] == 0) return;
    if (c.linenoiseHistoryAdd(line) == 1) {
        _ = c.linenoiseHistorySave(history_file_path.ptr);
    }
}

pub const Chat = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    tokenizer: zml.tokenizer.Tokenizer,
    session: models.Session,
    tokens: std.ArrayList(u32),

    /// Debug: recompute the full prefill every step instead of running the
    /// incremental decode graph. Isolates cache bugs from model math.
    recompute: bool = false,
    /// Debug: stop after this many generated tokens (step-1 activation diffs).
    step_limit: ?usize = null,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        tokenizer: zml.tokenizer.Tokenizer,
        compiled_model: *models.CompiledModel,
        model_buffers: *models.Buffers,
    ) !Chat {
        var tokens: std.ArrayList(u32) = try .initCapacity(allocator, compiled_model.seqlen);
        errdefer tokens.deinit(allocator);

        const session = try compiled_model.newSession(
            allocator,
            io,
            platform,
            model_buffers,
            tokenizer,
        );

        return .{
            .allocator = allocator,
            .io = io,
            .platform = platform,
            .tokenizer = tokenizer,
            .session = session,
            .tokens = tokens,
        };
    }

    pub fn deinit(self: *Chat) void {
        self.tokens.deinit(self.allocator);
        self.session.deinit();
    }

    pub const RunOnceOptions = struct {
        profile: bool = false,
    };

    pub const RunResult = struct {
        generated_tokens: usize,
        decode_ns: i128,
    };

    pub fn runOnce(self: *Chat, prompt: []const u8, opts: RunOnceOptions) !void {
        var stdout = std.Io.File.stdout().writerStreaming(self.io, &.{});
        defer stdout.interface.flush() catch {};
        _ = try self.runOnceTo(prompt, "", &stdout.interface, opts.profile, false);
    }

    /// Run one user turn, optionally after an assistant prefix, and optionally
    /// without the human-readable prefill/decode banners. Used by the batch
    /// evaluation mode, which captures the raw continuation in memory.
    pub fn runOnceTo(
        self: *Chat,
        prompt: []const u8,
        prefix: []const u8,
        stdout: *std.Io.Writer,
        profile: bool,
        quiet: bool,
    ) !RunResult {
        const prompt_tokens = try self.session.tokenizePromptWithPrefix(self.allocator, prompt, prefix);
        defer self.allocator.free(prompt_tokens);

        var profiler: ?zml.Platform.Profiler = null;
        defer if (profiler) |*p| p.deinit();

        if (profile) {
            var session_id_buf: [64]u8 = undefined;
            const session_id = try std.fmt.bufPrint(
                &session_id_buf,
                "llm-runonce-{d}",
                .{@as(u64, @intCast(std.Io.Clock.now(.real, self.io).toNanoseconds()))},
            );
            profiler = try self.platform.profiler(self.allocator, self.io, .{
                .session_id = session_id,
            });
            try profiler.?.start();
        }

        if (!quiet) {
            try stdout.writeAll("\x1b[2mprefill...\x1b[0m");
            try stdout.flush();
        }
        try self.tokens.appendSlice(self.allocator, prompt_tokens);
        try self.session.runPrefill(self.tokens.items);
        if (!quiet) {
            try stdout.writeAll("\r          \r");
            try stdout.flush();
        }

        const decode_start: std.Io.Timestamp = .now(self.io, .awake);
        const before = self.tokens.items.len;
        if (self.recompute) {
            try self.runRecompute(stdout);
        } else {
            try self.session.runDecode(&self.tokens, stdout, self.step_limit);
        }
        const decode_duration = decode_start.untilNow(self.io, .awake);
        const generated = self.tokens.items.len - before;

        if (!quiet) {
            try stdout.writeAll("\n\n");
            try stdout.print("\x1b[36mdecode\x1b[0m \x1b[2m{f} · {:.1}tok/s\x1b[0m\n\n\n", .{
                decode_duration,
                tokensPerSecond(decode_duration, generated),
            });
        }

        _ = if (profiler) |*p| try p.stop() else null;
        try stdout.flush();
        return .{ .generated_tokens = generated, .decode_ns = @intCast(decode_duration.nanoseconds) };
    }

    pub fn runInteractive(self: *Chat, initial_prompt: []const u8) !void {
        var turn_tokens = try self.session.tokenizePrompt(self.allocator, initial_prompt);
        defer self.allocator.free(turn_tokens);

        var stdout = std.Io.File.stdout().writerStreaming(self.io, &.{});

        while (self.tokens.items.len <= self.session.maxTokens()) {
            try self.runPrefill(turn_tokens, &stdout.interface);
            try self.runDecodeTurn(&stdout.interface);

            turn_tokens = if (self.tokens.items.len >= self.session.maxTokens()) b: {
                self.allocator.free(turn_tokens);
                break :b try self.allocator.alloc(u32, 0);
            } else try self.readNextTurn(turn_tokens, &stdout.interface) orelse return;
            if (self.tokens.items.len + turn_tokens.len >= self.session.maxTokens()) {
                log.warn("Not enough tokens remaining ({} available, {} needed). Consider using a higher seqlen, for example: `--seqlen={d}`.", .{
                    self.session.maxTokens() -| self.tokens.items.len,
                    turn_tokens.len,
                    std.math.ceilPowerOfTwo(u32, self.session.maxTokens() + 1) catch std.math.maxInt(u32),
                });
                return;
            }
        }
    }

    fn runPrefill(self: *Chat, prompt_tokens: []const u32, stdout: *std.Io.Writer) !void {
        if (prompt_tokens.len + self.tokens.items.len > self.session.maxTokens()) {
            return error.PromptTooLong;
        }
        try stdout.writeAll("\x1b[2mprefill...\x1b[0m");
        try stdout.flush();

        try self.tokens.appendSlice(self.allocator, prompt_tokens);
        try self.session.runPrefill(self.tokens.items);

        try stdout.writeAll("\r          \r");
        try stdout.flush();
    }

    fn runRecompute(self: *Chat, stdout: *std.Io.Writer) !void {
        var decoder = try self.tokenizer.decoder();
        defer decoder.deinit();
        const out_tokens_buffer: []u8 = try self.allocator.alloc(u8, 1024);
        defer self.allocator.free(out_tokens_buffer);
        const start: std.Io.Timestamp = .now(self.io, .awake);
        const before = self.tokens.items.len;
        var steps: usize = 0;
        while (true) {
            if (self.step_limit) |limit| if (steps >= limit) break;
            const token_id = self.session.nextToken();
            if (token_id == self.session.eosToken()) break;
            const token = try decoder.feedOne(token_id, out_tokens_buffer);
            try stdout.writeAll(token);
            try stdout.flush();
            try self.tokens.append(self.allocator, token_id);
            if (self.tokens.items.len >= self.session.maxTokens()) break;
            try self.session.runPrefill(self.tokens.items);
            steps += 1;
        }
        try stdout.print("\n\n\x1b[36mrecompute\x1b[0m \x1b[2m{f} · {d} tok\x1b[0m\n\n\n", .{
            start.untilNow(self.io, .awake),
            self.tokens.items.len - before,
        });
        try stdout.flush();
    }

    fn runDecodeTurn(self: *Chat, stdout: *std.Io.Writer) !void {
        const decode_start: std.Io.Timestamp = .now(self.io, .awake);
        const decode_pos_before = self.tokens.items.len;
        try self.session.runDecode(&self.tokens, stdout, self.step_limit);
        const decode_duration = decode_start.untilNow(self.io, .awake);
        const decode_tokens: u64 = self.tokens.items.len - decode_pos_before;

        try stdout.writeAll("\n\n");
        try stdout.print("\x1b[36mdecode\x1b[0m \x1b[2m{f} · {:.1}tok/s\x1b[0m\n\n\n", .{
            decode_duration,
            tokensPerSecond(decode_duration, decode_tokens),
        });

        try stdout.flush();
    }

    fn readNextTurn(self: *Chat, previous_turn_tokens: []const u32, stdout: *std.Io.Writer) !?[]const u32 {
        while (true) {
            const line = c.linenoise(prompt_prefix.ptr) orelse {
                try stdout.print("\x1b[2m{}/{} tokens used\x1b[0m\n\n", .{ self.tokens.items.len, self.session.maxTokens() });
                try stdout.flush();
                return null;
            };
            defer c.linenoiseFree(line);

            rememberPrompt(line);
            const input = std.mem.sliceTo(line, 0);
            if (input.len == 0) continue;

            self.allocator.free(previous_turn_tokens);
            return try self.session.tokenizeTurn(self.allocator, input);
        }
    }
};

fn tokensPerSecond(duration: std.Io.Duration, tokens: u64) f64 {
    if (tokens == 0) return 0;
    const seconds = @as(f64, @floatFromInt(duration.toNanoseconds())) / 1e9;
    if (seconds <= 0) return 0;
    return @as(f64, @floatFromInt(tokens)) / seconds;
}
