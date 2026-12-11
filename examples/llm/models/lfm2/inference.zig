const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const common = @import("../common.zig");
const Phase = common.Phase;
const model = @import("model.zig");

const log = std.log.scoped(.lfm);

pub const CompilationParameters = struct {
    hidden_dim: usize,
    batch_dim: usize,
    rng: zml.Tensor.Rng,
    cache: model.Cache,
    attention_metadata: zml.attention.Metadata,
    attention_parameters: zml.attention.Parameters,
    /// Sliding-window layers always run on the stablehlo mask path: the
    /// flash-attention kernels have no local window.
    sliding_attention_metadata: zml.attention.Metadata = .{ .stablehlo = {} },
    sliding_attention_parameters: zml.attention.Parameters = .{ .stablehlo = {} },
    seqlen: u32,
    meshes: common.Meshes,
    steering: ?*const zml.glp.Vector = null,

    pub fn init(mdl: model.Model, config: model.Config, seqlen: u32, backend: zml.attention.Backend, meshes: common.Meshes, steering: ?*const zml.glp.Vector) CompilationParameters {
        stdx.debug.assert(seqlen >= config.conv_L_cache, "seqlen ({}) must be at least conv_L_cache ({})", .{ seqlen, config.conv_L_cache });
        const cache: model.Cache = .{
            .kv = .init(.init(.{
                .layer = mdl.num_attention_layers,
                .batch = 1,
                .k = seqlen,
                .h = config.num_key_value_heads,
                .hd = config.headDim(),
            }, mdl.embed_tokens.weight.dtype()), meshes.model),
            .conv = .init(.init(.{
                .layer = mdl.num_conv_layers,
                .batch = 1,
                .seq = config.conv_L_cache,
                .d = config.hidden_size,
            }, mdl.embed_tokens.weight.dtype())),
        };

        return .{
            .hidden_dim = config.hidden_size,
            .batch_dim = 1,
            .rng = .init(),
            .cache = cache,
            .attention_metadata = .init(.fromBackend(backend)),
            .attention_parameters = .init(.fromBackend(backend)),
            .seqlen = seqlen,
            .meshes = meshes,
            .steering = steering,
        };
    }
};

pub const CompilationOptions = CompilationParameters;

pub const Args = struct {
    io: std.Io,
    tokens_buf: *zml.Buffer,
    next_token_buf: *zml.Buffer,
    tokens_pos_buf: *zml.Buffer,
    active_length_buf: *zml.Buffer,
    rng_buf: *zml.Bufferized(zml.Tensor.Rng),
    cache_buffers: *zml.Bufferized(model.Cache),
    attention_metadata_buffers: zml.Bufferized(zml.attention.Metadata),
};

pub const CompiledModel = struct {
    loaded_model: *const model.LoadedModel,
    prefill: KernelExe,
    decode: KernelExe,
    params: CompilationParameters,
    glp_buffers: ?zml.glp.Buffers,
    capture: ?*zml.glp.capture.Capture,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *zml.Platform,
        loaded_model: *const model.LoadedModel,
        mdl: model.Model,
        opts: CompilationParameters,
        capture: ?*zml.glp.capture.Capture,
        progress: *std.Progress.Node,
    ) !CompiledModel {
        const prefill = try compileKernel(allocator, io, platform, mdl, opts, opts.seqlen, .prefill, progress);
        errdefer prefill.deinit();
        const decode = try compileKernel(allocator, io, platform, mdl, opts, 1, .decode, progress);
        errdefer decode.deinit();
        const glp_buffers = if (opts.steering) |vector|
            try zml.glp.Buffers.init(allocator, io, platform, vector, mdl.layers.len)
        else
            null;
        return .{
            .loaded_model = loaded_model,
            .prefill = prefill,
            .decode = decode,
            .params = opts,
            .glp_buffers = glp_buffers,
            .capture = capture,
        };
    }

    pub fn deinit(self: *CompiledModel) void {
        if (self.glp_buffers) |*b| b.deinit();
        self.prefill.deinit();
        self.decode.deinit();
    }
};

pub const Inference = CompiledModel;

pub const KernelExe = struct {
    embed: zml.FnExe(model.TokenEmbedding.forward),
    conv: zml.FnExe(model.DecoderLayer.forward),
    self_attn: zml.FnExe(model.DecoderLayer.forward),
    sliding_attn: ?zml.FnExe(model.DecoderLayer.forward),
    sample: zml.FnExe(model.LmHead.forward),
    glp: ?zml.FnExe(zml.glp.apply),

    pub fn deinit(self: *const KernelExe) void {
        self.embed.deinit();
        self.conv.deinit();
        self.self_attn.deinit();
        if (self.sliding_attn) |*exe| exe.deinit();
        self.sample.deinit();
        if (self.glp) |*exe| exe.deinit();
    }
};

pub const KernelRunner = struct {
    embed: zml.FnExe(model.TokenEmbedding.forward).Runner(.{.embedding}),
    layers: []zml.FnExe(model.DecoderLayer.forward).Runner(.{.layer}),
    kinds: []model.OperatorKind,
    sample: zml.FnExe(model.LmHead.forward).Runner(.{ .lm_head, .embed_tokens }),

    pub fn init(allocator: std.mem.Allocator, exe: *const KernelExe, mdl: model.Model, buffers: *const model.Buffers) !KernelRunner {
        var embed = try zml.FnExe(model.TokenEmbedding.forward).Runner(.{.embedding}).init(&exe.embed, allocator, .{ .embedding = buffers.embed_tokens });
        errdefer embed.deinit(allocator);

        const layers = try allocator.alloc(zml.FnExe(model.DecoderLayer.forward).Runner(.{.layer}), buffers.layers.len);
        errdefer allocator.free(layers);
        const kinds = try allocator.alloc(model.OperatorKind, buffers.layers.len);
        errdefer allocator.free(kinds);
        var initialized_layers: usize = 0;
        errdefer for (layers[0..initialized_layers]) |*layer| layer.deinit(allocator);
        for (layers, kinds, buffers.layers, mdl.layers) |*layer, *kind, layer_buffers, mdl_layer| {
            kind.* = mdl_layer.operatorKind();
            const layer_exe: *const zml.FnExe(model.DecoderLayer.forward) = switch (kind.*) {
                .conv => &exe.conv,
                .full_attention => &exe.self_attn,
                .sliding_attention => if (exe.sliding_attn) |_| &exe.sliding_attn.? else @panic("model has a sliding_attention layer but no sliding kernel was compiled"),
            };
            layer.* = try zml.FnExe(model.DecoderLayer.forward).Runner(.{.layer}).init(layer_exe, allocator, .{ .layer = layer_buffers });
            initialized_layers += 1;
        }

        var sample = try zml.FnExe(model.LmHead.forward).Runner(.{ .lm_head, .embed_tokens }).init(&exe.sample, allocator, .{
            .lm_head = buffers.lm_head,
            .embed_tokens = buffers.embed_tokens,
        });
        errdefer sample.deinit(allocator);

        return .{ .embed = embed, .layers = layers, .kinds = kinds, .sample = sample };
    }

    pub fn deinit(self: *KernelRunner, allocator: std.mem.Allocator) void {
        self.embed.deinit(allocator);
        for (self.layers) |*layer| layer.deinit(allocator);
        allocator.free(self.layers);
        allocator.free(self.kinds);
        self.sample.deinit(allocator);
    }
};

pub fn run(
    runner: *KernelRunner,
    args: Args,
    conv_cache_index_buffer: *zml.Buffer,
    kv_cache_index_buffer: *zml.Buffer,
    glp: ?*zml.glp.Runner,
    capture: ?*zml.glp.capture.Capture,
) void {
    var hidden_buffer: zml.Buffer = undefined;
    runner.embed.run(args.io, .{
        .inputs = .{
            .tokens = args.tokens_buf.*,
        },
        .outputs = .{ .hidden = &hidden_buffer },
    }, .{});
    defer hidden_buffer.deinit();

    const capture_row: ?usize = if (capture) |capture_| b: {
        if (capture_.complete or capture_.disabled) break :b null;
        const active = args.active_length_buf.getValue(u32, args.io) catch break :b null;
        if (active == 0) break :b null;
        break :b @intCast(active - 1);
    } else null;

    for (runner.layers, 0..) |*layer, layer_index| {
        // Sliding-window layers are compiled against the stablehlo backend,
        // whose metadata is empty; flash-attention layers keep the buffers the
        // session built for the selected backend.
        const attention_metadata: zml.Bufferized(zml.attention.Metadata) = switch (runner.kinds[layer_index]) {
            .sliding_attention => .{ .stablehlo = {} },
            else => args.attention_metadata_buffers,
        };
        layer.run(args.io, .{
            .inputs = .{
                .hidden = hidden_buffer,
                .tokens_position_offset = args.tokens_pos_buf.*,
                .active_length = args.active_length_buf.*,
                .cache = args.cache_buffers.*,
                .conv_cache_index = conv_cache_index_buffer.*,
                .kv_cache_index = kv_cache_index_buffer.*,
                .attention_metadata = attention_metadata,
            },
            .outputs = .{
                .hidden = &hidden_buffer,
                .cache = args.cache_buffers,
                .conv_cache_index = conv_cache_index_buffer,
                .kv_cache_index = kv_cache_index_buffer,
            },
        }, .{});
        if (glp) |steering| steering.projectLayer(args.io, layer_index, &hidden_buffer);
        if (capture_row) |row| capture.?.recordLayer(args.io, layer_index, hidden_buffer, row);
    }
    if (capture_row != null) {
        if (!capture.?.disabled) capture.?.complete = true;
    }

    runner.sample.run(args.io, .{
        .inputs = .{
            .hidden = hidden_buffer,
            .tokens = args.tokens_buf.*,
            .active_length = args.active_length_buf.*,
            .rng = args.rng_buf.*,
        },
        .outputs = .{
            .tokens = args.next_token_buf,
            .rng = args.rng_buf,
        },
    }, .{});
}

fn compileKernel(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    mdl: model.Model,
    opts: CompilationOptions,
    seqlen: u32,
    phase: Phase,
    progress: *std.Progress.Node,
) !KernelExe {
    const embed = try compileEmbed(allocator, io, platform, mdl.embed_tokens, opts, seqlen, phase, progress);
    errdefer embed.deinit();
    const conv_layer = try compileLayer(allocator, io, platform, mdl, opts, seqlen, .conv, phase, progress);
    errdefer conv_layer.deinit();
    const attn_layer = try compileLayer(allocator, io, platform, mdl, opts, seqlen, .full_attention, phase, progress);
    errdefer attn_layer.deinit();
    const has_sliding = for (mdl.layers) |layer| {
        if (layer.operatorKind() == .sliding_attention) break true;
    } else false;
    const sliding_layer = if (has_sliding)
        try compileLayer(allocator, io, platform, mdl, opts, seqlen, .sliding_attention, phase, progress)
    else
        null;
    errdefer if (sliding_layer) |*exe| exe.deinit();
    const sample = try compileSample(allocator, io, platform, mdl, opts, seqlen, phase, progress);
    errdefer sample.deinit();
    const glp = if (opts.steering != null)
        try compileGlp(allocator, io, platform, mdl, opts, seqlen, phase, progress)
    else
        null;
    errdefer if (glp) |*exe| exe.deinit();
    return .{
        .embed = embed,
        .conv = conv_layer,
        .self_attn = attn_layer,
        .sliding_attn = sliding_layer,
        .sample = sample,
        .glp = glp,
    };
}

fn compileGlp(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    mdl: model.Model,
    opts: CompilationOptions,
    seqlen: u32,
    phase: Phase,
    progress: *std.Progress.Node,
) !zml.FnExe(zml.glp.apply) {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start(phase.startMessage("glp steering"), 1);
    defer node.end();
    const from: std.Io.Timestamp = .now(io, .awake);
    defer phase.logCompileDone(log, "glp steering", io, from);

    const steering = opts.steering.?;
    return zml.FnExe(zml.glp.apply).compile(allocator, io, platform, .{
        .meshes = &opts.meshes.all(),
        .program_name = phase.programName("lfm2", "glp"),
    }, .{.{
        .hidden = zml.Tensor.init(.{ .batch = opts.batch_dim, .seq = seqlen, .d = opts.hidden_dim }, mdl.embed_tokens.weight.dtype()),
        .directions = zml.Tensor.init(.{ .rank = steering.rank, .d = steering.width }, .f32),
        .alphas = zml.Tensor.init(.{ .rank = steering.rank }, .f32),
    }});
}

fn compileEmbed(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    embed_tokens: model.TokenEmbedding,
    opts: CompilationOptions,
    seqlen: u32,
    phase: Phase,
    progress: *std.Progress.Node,
) !zml.FnExe(model.TokenEmbedding.forward) {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start(phase.startMessage("embed_tokens"), 1);
    defer node.end();
    const from: std.Io.Timestamp = .now(io, .awake);
    defer phase.logCompileDone(log, "embed_tokens", io, from);

    return zml.FnExe(model.TokenEmbedding.forward).compile(allocator, io, platform, .{
        .meshes = &opts.meshes.all(),
        .program_name = phase.programName("lfm2", "embed_tokens"),
    }, .{.{
        .embedding = embed_tokens,
        .tokens = zml.Tensor.init(.{ .batch = opts.batch_dim, .seq = seqlen }, .u32),
    }});
}

fn compileLayer(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    mdl: model.Model,
    opts: CompilationOptions,
    seqlen: u32,
    comptime kind: model.OperatorKind,
    phase: Phase,
    progress: *std.Progress.Node,
) !zml.FnExe(model.DecoderLayer.forward) {
    const label = switch (kind) {
        .conv => "conv layer",
        .full_attention => "attn layer",
        .sliding_attention => "sliding-attn layer",
    };
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start(phase.startMessage(label), 1);
    defer node.end();
    const from: std.Io.Timestamp = .now(io, .awake);
    defer phase.logCompileDone(log, label, io, from);

    const layer = for (mdl.layers) |candidate| {
        if (candidate.operatorKind() == kind) break candidate;
    } else unreachable;

    return zml.FnExe(model.DecoderLayer.forward).compile(allocator, io, platform, .{
        .meshes = &opts.meshes.all(),
        .program_name = phase.programName("lfm2", switch (kind) {
            .conv => "conv_layer",
            .full_attention => "attn_layer",
            .sliding_attention => "sliding_attn_layer",
        }),
    }, .{.{
        .layer = layer,
        .hidden = zml.Tensor.init(.{ .batch = opts.batch_dim, .seq = seqlen, .d = opts.hidden_dim }, mdl.embed_tokens.weight.dtype()),
        .tokens_position_offset = zml.Tensor.init(.{ .batch = opts.batch_dim }, .u32),
        .active_length = .init(.{}, .u32),
        .cache = opts.cache,
        .conv_cache_index = zml.Tensor.init(.{}, .u32),
        .kv_cache_index = zml.Tensor.init(.{}, .u32),
        .attention_metadata = switch (kind) {
            .sliding_attention => opts.sliding_attention_metadata,
            else => opts.attention_metadata,
        },
        .attention_parameters = switch (kind) {
            .sliding_attention => opts.sliding_attention_parameters,
            else => opts.attention_parameters,
        },
        .conv_parameters = .{ .is_prefill = phase.isPrefill() },
    }});
}

fn compileSample(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *zml.Platform,
    mdl: model.Model,
    opts: CompilationOptions,
    seqlen: u32,
    phase: Phase,
    progress: *std.Progress.Node,
) !zml.FnExe(model.LmHead.forward) {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start(phase.startMessage("lm_head"), 1);
    defer node.end();
    const from: std.Io.Timestamp = .now(io, .awake);
    defer phase.logCompileDone(log, "lm_head", io, from);

    return zml.FnExe(model.LmHead.forward).compile(allocator, io, platform, .{
        .meshes = &opts.meshes.all(),
        .program_name = phase.programName("lfm2", "lm_head"),
    }, .{.{
        .lm_head = mdl.lm_head,
        .embed_tokens = mdl.embed_tokens,
        .hidden = zml.Tensor.init(.{ .batch = opts.batch_dim, .seq = seqlen, .d = opts.hidden_dim }, mdl.embed_tokens.weight.dtype()),
        .tokens = .init(.{ .batch = opts.batch_dim, .seq = seqlen }, .u32),
        .active_length = .init(.{}, .u32),
        .rng = opts.rng,
    }});
}
