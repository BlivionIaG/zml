const std = @import("std");

const c = @import("c");
const zml = @import("zml");
const stdx = zml.stdx;

const chat = @import("chat.zig");
const models = @import("models.zig");

pub const std_options: std.Options = .{
    .log_level = .info,
};

const log = std.log.scoped(.llm);

const Args = struct {
    model: []const u8,
    prompt: ?[]const u8 = null,
    seqlen: u32 = 2048,
    topk: u32 = 4,
    backend: ?enum { stablehlo, cute, nki, metal } = null,
    profile: bool = false,
    /// Path to a GLP vector (GGUF) applied to the residual stream after each
    /// steered decoder layer.
    glp: ?[]const u8 = null,
    /// Override `glp.alpha_default`; the file's per-layer and per-direction
    /// scales still multiply in.
    glp_alpha: ?f32 = null,
    /// Write the last-token residual of every decoder layer for this prompt
    /// (a ZMLH capture for `glp derive`).
    dump_hidden: ?[]const u8 = null,
    /// Assistant prefix appended before generation (response-contrast capture).
    prefill: []const u8 = "",
    /// Recompute prefill each decode step (bypasses KV/conv decode cache).
    recompute_decode: bool = false,
    /// Stop after this many generated tokens.
    decode_steps: ?usize = null,
    /// Number of CPU PJRT devices. The default of 4 shards the model and adds
    /// cross-device collectives per layer; a single device is much faster for
    /// one-model serving on a workstation.
    cpu_devices: u32 = 1,
    /// Force a PJRT target instead of auto-selecting the first available one.
    platform: ?[]const u8 = null,
    /// Run every line of this file as an independent prompt in one process.
    prompts_file: ?[]const u8 = null,
    /// Write batch results as JSONL instead of stdout.
    output_jsonl: ?[]const u8 = null,

    pub const help =
        \\ Use llm --model=<path> [options]
        \\
        \\ Run text generation with a model selected from `model_type` in the `config.json`.
        \\
        \\ Options:
        \\   --model=<path>      Path to the model repository (required)
        \\   --prompt=<string>   Prompt to use for generation (default: none)
        \\   --seqlen=<number>   Sequence length (default: 2048)
        \\   --topk=<number>     Top-k sampling cutoff (default: 4)
        \\   --backend=<text>    Attention backend to use ([stablehlo, cute, nki, metal], default: auto-selection)
        \\   --profile           Capture a PJRT profile for non-interactive runs and write a Perfetto trace
        \\   --glp=<path>        GLP vector (GGUF) to project into the residual stream after steered layers
        \\   --glp-alpha=<float> Override the vector's glp.alpha_default
        \\   --dump-hidden=<path> Capture per-layer last-token residuals (ZMLH) for this prompt
        \\   --prefill=<text>    Assistant prefix placed before generation (capture/style)
        \\   --decode-steps=<n>  Stop after this many generated tokens
        \\   --recompute-decode  Recompute prefill each step (bypasses KV/conv decode cache)
        \\   --cpu-devices=<n>   CPU PJRT device count (default 1; 4 shards the model)
        \\   --platform=<text>   PJRT target (cpu, cuda, rocm, metal, tpu, ...); default auto
        \\   --prompts-file=<path> Run every line as an independent prompt in one process
        \\   --output-jsonl=<path> Batch results as JSONL (default: stdout)
        \\
    ;
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;

    // `bazel run` executes binaries from Bazel's runfiles tree by default.
    // If available, switch back to the shell's original working directory.
    if (init.environ_map.get("BUILD_WORKING_DIRECTORY")) |build_working_directory| {
        var working_dir = try std.Io.Dir.openDirAbsolute(init.io, build_working_directory, .{});
        defer working_dir.close(init.io);
        try std.process.setCurrentDir(init.io, working_dir);
    }

    const args = stdx.flags.parse(init.minimal.args, Args);

    //
    // Virtual File Systems
    //
    var vfs_file: zml.io.VFS.File = .init(allocator, init.io, .{});
    defer vfs_file.deinit();

    var http_client: std.http.Client = .{ .allocator = allocator, .io = init.io };
    defer http_client.deinit();

    var hf_vfs: zml.io.VFS.HF = try .auto(allocator, init.io, &http_client, init.environ_map);
    defer hf_vfs.deinit();

    var s3_vfs: zml.io.VFS.S3 = try .auto(allocator, init.io, &http_client, init.environ_map);
    defer s3_vfs.deinit();

    var gcs_vfs: zml.io.VFS.GCS = try .auto(allocator, init.io, &http_client, init.environ_map);
    defer gcs_vfs.deinit();

    var vfs: zml.io.VFS = try .init(allocator, init.io);
    defer vfs.deinit();

    try vfs.register("file", vfs_file.io());
    try vfs.register("gs", gcs_vfs.io());
    try vfs.register("hf", hf_vfs.io());
    try vfs.register("s3", s3_vfs.io());

    const io = vfs.io();

    //
    // Platform and Backend Selection
    //
    const platform: *zml.Platform = if (args.platform) |name|
        try .init(allocator, io, std.meta.stringToEnum(zml.Target, name) orelse return error.UnknownPlatform, .{ .cpu = .{ .device_count = args.cpu_devices } })
    else
        try .auto(allocator, io, .{ .cpu = .{ .device_count = args.cpu_devices } });
    defer platform.deinit(allocator, io);

    log.info("\n{f}", .{platform.fmtVerbose()});

    const backend: zml.attention.Backend = if (args.backend) |selected| switch (selected) {
        .stablehlo => .{ .stablehlo = {} },
        .cute => .{ .flash_attention = .cute },
        .nki => .{ .flash_attention = .nki },
        .metal => .{ .flash_attention = .metal },
    } else zml.attention.Backend.auto(platform);
    log.info("Selected backend: {}", .{backend});

    //
    // Model initialization
    //
    log.info("Resolving model repository..", .{});
    const repo = try zml.safetensors.resolveModelRepo(io, args.model);
    defer repo.close(io);

    log.info("Initializing model..", .{});
    var registry: zml.safetensors.TensorRegistry = try .fromRepo(allocator, io, repo);
    defer registry.deinit();

    // Defines how the model's tensors are sharded across the available devices.
    const meshes: models.Meshes = try .init(platform);
    var store: zml.io.TensorStore = .fromRegistry(allocator, &registry, &meshes.all());
    defer store.deinit();

    const generation: models.GenerationOptions = .{
        .sampling_strategy = .{
            .topk = args.topk,
        },
    };

    var model = try models.LoadedModel.load(allocator, io, repo, store.view(), generation);
    defer model.deinit(allocator);

    var glp_vector: ?zml.glp.Vector = null;
    defer if (glp_vector) |*vector| vector.deinit();
    if (args.glp) |path| {
        const limits = model.glpLimits() orelse return error.GlpSteeringUnsupportedModel;
        log.info("Loading GLP vector {s}..", .{path});
        const bytes = try readFile(allocator, io, path);
        defer allocator.free(bytes);
        glp_vector = try zml.glp.spec.parse(allocator, bytes, limits);
        const vector = &glp_vector.?;
        if (args.glp_alpha) |alpha| {
            if (!std.math.isFinite(alpha)) return error.InvalidGlpAlpha;
            vector.alpha_default = alpha;
        }
        if (vector.diagnostics.transferred) {
            log.warn("GLP vector was derived at {s} but applies at residual_stream_post_layer; it edits a stream distribution it was not measured on", .{vector.derived_at orelse "?"});
        }
        if (vector.diagnostics.content_hash_mismatch) log.warn("GLP vector glp.content_sha256 does not match its tensor bytes", .{});
        log.info("GLP steering: {} layers, width {d}, rank {d}, alpha_default {d}", .{
            vector.layers.len,
            vector.width,
            vector.rank,
            vector.alpha_default,
        });
    }

    var capture: ?zml.glp.capture.Capture = null;
    defer if (capture) |*capture_ptr| capture_ptr.deinit();
    if (args.dump_hidden != null) {
        const limits = model.glpLimits() orelse return error.GlpSteeringUnsupportedModel;
        capture = try .init(allocator, limits.num_layers.?, limits.hidden_size.?);
    }

    //
    // Load the model and compile it
    //
    var progress = std.Progress.start(io, .{ .root_name = args.model });
    errdefer progress.end();

    var tokenizer = try loadTokenizer(allocator, io, repo, &progress);
    defer tokenizer.deinit();

    var compiled_model = try allocator.create(models.CompiledModel);
    defer allocator.destroy(compiled_model);
    compiled_model.* = try models.LoadedModel.compile(&model, allocator, io, platform, backend, meshes, args.seqlen, if (glp_vector) |*vector| vector else null, if (capture) |*capture_ptr| capture_ptr else null, &progress);
    defer compiled_model.deinit();

    // Load buffers after the model compilation to be sure to give enough room to the autotune.
    var model_buffers = try models.LoadedModel.loadBuffers(&model, allocator, io, platform, &store, &progress);
    defer model.unloadBuffers(&model_buffers, allocator);

    progress.end();

    if (args.prompts_file) |prompts_path| {
        if (args.dump_hidden != null) return error.BatchCaptureUnsupported;
        try runBatch(
            allocator,
            io,
            platform,
            tokenizer,
            compiled_model,
            &model_buffers,
            prompts_path,
            args.output_jsonl,
            args.prefill,
            args.recompute_decode,
            args.decode_steps,
        );
        return;
    }

    //
    // We're ready to go! Let's start a chat...
    //
    try printZmlLogo(io, init.environ_map);

    const interactive = args.prompt == null;
    const prompt = if (args.prompt) |prompt_arg| b: {
        break :b try allocator.dupe(u8, prompt_arg);
    } else b: {
        chat.initHistory();
        const line = c.linenoise(chat.prompt_prefix) orelse return;
        defer c.linenoiseFree(line);
        chat.rememberPrompt(line);
        break :b try allocator.dupe(u8, std.mem.sliceTo(line, 0));
    };
    defer allocator.free(prompt);

    var llm_chat = try chat.Chat.init(
        allocator,
        io,
        platform,
        tokenizer,
        compiled_model,
        &model_buffers,
    );
    defer llm_chat.deinit();
    llm_chat.recompute = args.recompute_decode;
    llm_chat.step_limit = args.decode_steps;

    if (interactive) {
        try llm_chat.runInteractive(prompt);
    } else {
        var stdout = std.Io.File.stdout().writerStreaming(io, &.{});
        _ = try llm_chat.runOnceTo(prompt, args.prefill, &stdout.interface, args.profile, false);
        try stdout.interface.flush();
    }

    if (args.dump_hidden) |path| {
        const capture_ = if (capture) |*capture_ptr| capture_ptr else return error.CaptureNotInitialized;
        if (capture_.disabled or !capture_.complete) return error.CaptureFailed;
        try capture_.write(io, path);
        log.info("wrote activation capture {s}", .{path});
    }
}

fn readPrompts(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![][]const u8 {
    const bytes = try readFile(allocator, io, path);
    defer allocator.free(bytes);
    var prompts: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (prompts.items) |line| allocator.free(line);
        prompts.deinit(allocator);
    }
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        try prompts.append(allocator, try allocator.dupe(u8, line));
    }
    return prompts.toOwnedSlice(allocator);
}

fn freePrompts(allocator: std.mem.Allocator, prompts: [][]const u8) void {
    for (prompts) |line| allocator.free(line);
    allocator.free(prompts);
}

fn stripAnsiAlloc(allocator: std.mem.Allocator, input: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < input.len) {
        if (input[i] == 0x1b and i + 1 < input.len and input[i + 1] == '[') {
            var j = i + 2;
            while (j < input.len and input[j] != 'm') j += 1;
            i = if (j < input.len) j + 1 else input.len;
            continue;
        }
        try out.append(allocator, input[i]);
        i += 1;
    }
    return out.toOwnedSlice(allocator);
}

fn writeJsonString(writer: *std.Io.Writer, value: []const u8) !void {
    try writer.writeAll("\"");
    for (value) |byte| switch (byte) {
        '"' => try writer.writeAll("\\\""),
        '\\' => try writer.writeAll("\\\\"),
        '\n' => try writer.writeAll("\\n"),
        '\r' => try writer.writeAll("\\r"),
        '\t' => try writer.writeAll("\\t"),
        0...8, 11, 12, 14...31 => try writer.print("\\u{x:0>4}", .{byte}),
        else => try writer.writeByte(byte),
    };
    try writer.writeAll("\"");
}

fn runBatch(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    tokenizer: zml.tokenizer.Tokenizer,
    compiled_model: *models.CompiledModel,
    model_buffers: *models.Buffers,
    prompts_path: []const u8,
    output_path: ?[]const u8,
    prefill: []const u8,
    recompute: bool,
    step_limit: ?usize,
) !void {
    const prompts = try readPrompts(allocator, io, prompts_path);
    defer freePrompts(allocator, prompts);

    var jsonl: std.Io.Writer.Allocating = .init(allocator);
    defer jsonl.deinit();

    const started: std.Io.Timestamp = .now(io, .awake);
    for (prompts, 0..) |prompt, i| {
        var llm_chat = try chat.Chat.init(allocator, io, platform, tokenizer, compiled_model, model_buffers);
        defer llm_chat.deinit();
        llm_chat.recompute = recompute;
        llm_chat.step_limit = step_limit;

        var generated: std.Io.Writer.Allocating = .init(allocator);
        defer generated.deinit();

        const result = try llm_chat.runOnceTo(prompt, prefill, &generated.writer, false, true);
        const text = try stripAnsiAlloc(allocator, generated.written());
        defer allocator.free(text);

        try jsonl.writer.writeAll("{\"prompt\":");
        try writeJsonString(&jsonl.writer, prompt);
        try jsonl.writer.writeAll(",\"prefill\":");
        try writeJsonString(&jsonl.writer, prefill);
        try jsonl.writer.writeAll(",\"output\":");
        try writeJsonString(&jsonl.writer, text);
        try jsonl.writer.print(",\"generated_tokens\":{d},\"decode_ms\":{d:.1}}}\n", .{
            result.generated_tokens,
            @as(f64, @floatFromInt(result.decode_ns)) / 1e6,
        });
        log.info("batch {d}/{d}: {d} tokens", .{ i + 1, prompts.len, result.generated_tokens });
    }

    log.info("batch finished in {f}", .{started.untilNow(io, .awake)});
    if (output_path) |path| {
        var file = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer file.close(io);
        var buffer: [4096]u8 = undefined;
        var writer = file.writer(io, &buffer);
        try writer.interface.writeAll(jsonl.written());
        try writer.interface.flush();
    } else {
        var stdout = std.Io.File.stdout().writerStreaming(io, &.{});
        try stdout.interface.writeAll(jsonl.written());
        try stdout.interface.flush();
    }
}

fn readFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const length = try file.length(io);
    var buffer: [4096]u8 = undefined;
    var reader = file.reader(io, &buffer);
    return try reader.interface.readAlloc(allocator, length);
}

fn loadTokenizer(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, progress: *std.Progress.Node) !zml.tokenizer.Tokenizer {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start("Loading tokenizer...", 1);
    defer node.end();
    const now: std.Io.Timestamp = .now(io, .awake);
    defer log.info("Loaded tokenizer [{f}]", .{now.untilNow(io, .awake)});
    const bytes = b: {
        const file = try dir.openFile(io, "tokenizer.json", .{});
        defer file.close(io);
        var reader = file.reader(io, &.{});
        break :b try reader.interface.readAlloc(allocator, try file.length(io));
    };
    defer allocator.free(bytes);

    return try .fromBytes(allocator, bytes);
}

pub fn printZmlLogo(io: std.Io, environ_map: *const std.process.Environ.Map) !void {
    const stdout = std.Io.File.stdout();
    const logo_options: zml.logo.Options = .{
        .color_support = zml.logo.detectColorSupport(io, stdout, environ_map),
    };
    var writer = stdout.writerStreaming(io, &.{});
    try writer.interface.writeAll("\n\n");
    try zml.logo.writeZmlArt(&writer.interface, logo_options);
    try writer.interface.writeAll("\n\n\n");
    try writer.interface.flush();
}
