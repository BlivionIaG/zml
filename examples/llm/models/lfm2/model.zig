const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const common = @import("../common.zig");
const inference = @import("inference.zig");

const log = std.log.scoped(.lfm);

pub const Config = struct {
    architectures: ?[]const []const u8 = null,
    block_auto_adjust_ff_dim: ?bool = null,
    block_dim: ?u32 = null,
    block_ff_dim: ?u32 = null,
    block_ffn_dim_multiplier: ?f32 = null,
    block_mlp_init_scale: ?f32 = null,
    block_multiple_of: ?u32 = null,
    block_norm_eps: ?f32 = null,
    block_out_init_scale: ?f32 = null,
    block_use_swiglu: ?bool = null,
    block_use_xavier_init: ?bool = null,
    bos_token_id: u32,
    conv_L_cache: u32,
    conv_bias: bool = false,
    conv_dim: ?u32 = null,
    conv_use_xavier_init: ?bool = null,
    dtype: ?[]const u8 = null,
    eos_token_id: u32,
    /// Explicit per-head width on LFM3; LFM2 derives it from hidden_size.
    head_dim: ?u32 = null,
    hidden_size: u32,
    initializer_range: ?f32 = null,
    intermediate_size: u32,
    layer_types: []const []const u8,
    max_position_embeddings: u32,
    model_type: []const u8,
    norm_eps: f32,
    num_attention_heads: u32,
    num_heads: ?u32 = null,
    num_hidden_layers: u32,
    num_key_value_heads: u32,
    pad_token_id: u32,
    /// LFM3 keeps one rope config per attention layer type.
    rope_parameters: ?RopeParameters = null,
    rope_theta: ?f32 = null,
    sliding_window: ?u32 = null,
    tie_embedding: ?bool = null,
    tie_word_embeddings: ?bool = null,
    transformers_version: ?[]const u8 = null,
    use_cache: ?bool = null,
    use_pos_enc: ?bool = null,
    /// LFM3 normalises the operator/FFN outputs before the residual adds.
    use_sandwich_norm: bool = false,
    vocab_size: u32,

    pub fn headDim(self: Config) usize {
        return @intCast(self.head_dim orelse self.hidden_size / self.num_attention_heads);
    }

    pub fn ropeOpts(self: Config, kind: OperatorKind) zml.nn.RopeOpts {
        const ropes = self.rope_parameters;
        const rope = if (ropes) |params| switch (kind) {
            .full_attention => params.full_attention,
            .sliding_attention => params.sliding_attention,
            .conv => null,
        } else null;
        const theta = if (rope) |r| r.rope_theta else (self.rope_theta orelse 10000.0);
        const partial = if (rope) |r| r.partial_rotary_factor else 1.0;
        const rope_type = if (rope) |r| r.rope_type else "default";
        const scaling: zml.nn.RopeOpts.Scaling = if (std.mem.eql(u8, rope_type, "proportional"))
            .{ .proportional = .{ .rope_theta = theta, .partial_rotary_factor = partial } }
        else if (std.mem.eql(u8, rope_type, "default"))
            .{ .default = .{ .rope_theta = theta } }
        else
            @panic("LFM: unsupported rope_type");
        return .{ .layout = .real_im_pass, .scaling = scaling };
    }
};

pub const RopeConfig = struct {
    partial_rotary_factor: f32 = 1.0,
    rope_theta: f32 = 10000.0,
    rope_type: []const u8 = "default",
};

pub const RopeParameters = struct {
    full_attention: ?RopeConfig = null,
    sliding_attention: ?RopeConfig = null,
};

/// LFM3-Omni nests the text backbone config under `text_config`; text-only
/// LFM2/LFM3 checkpoints are flat.
pub const ConfigFile = struct { text_config: ?Config = null };

pub const ParsedConfig = union(enum) {
    flat: std.json.Parsed(Config),
    nested: std.json.Parsed(ConfigFile),

    pub fn deinit(self: *ParsedConfig) void {
        switch (self.*) {
            inline else => |*parsed| parsed.deinit(),
        }
    }

    pub fn value(self: *const ParsedConfig) Config {
        return switch (self.*) {
            .flat => |parsed| parsed.value,
            .nested => |parsed| parsed.value.text_config.?,
        };
    }

    /// Checkpoint tensor prefix: the text backbone of an omni checkpoint is
    /// stored under `model.language_model`.
    pub fn weightsPrefix(self: *const ParsedConfig) []const u8 {
        return switch (self.*) {
            .flat => "model",
            .nested => "model.language_model",
        };
    }
};

fn parseConfigFile(allocator: std.mem.Allocator, io: std.Io, repo: std.Io.Dir) !ParsedConfig {
    if (common.parseConfig(Config, allocator, io, repo)) |flat| {
        return .{ .flat = flat };
    } else |flat_err| {
        var nested = common.parseConfig(ConfigFile, allocator, io, repo) catch return flat_err;
        errdefer nested.deinit();
        if (nested.value.text_config == null) return flat_err;
        return .{ .nested = nested };
    }
}

pub const LoadedModel = struct {
    inner: Model,
    parsed_config: ParsedConfig,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        repo: std.Io.Dir,
        store: zml.io.TensorStore.View,
        generation: common.GenerationOptions,
    ) !LoadedModel {
        var parsed_config = try parseConfigFile(allocator, io, repo);
        errdefer parsed_config.deinit();

        return .{
            .inner = .init(allocator, store, parsed_config.value(), generation, parsed_config.weightsPrefix()),
            .parsed_config = parsed_config,
        };
    }

    pub fn deinit(self: *LoadedModel, allocator: std.mem.Allocator) void {
        self.inner.deinit(allocator);
        self.parsed_config.deinit();
    }

    pub fn loadBuffers(
        self: *const LoadedModel,
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        store: *zml.io.TensorStore,
        progress: *std.Progress.Node,
    ) !Buffers {
        progress.increaseEstimatedTotalItems(store.view().count());
        const now: std.Io.Timestamp = .now(io, .awake);

        var buffers = try zml.mem.bufferize(allocator, Model, &self.inner);
        errdefer self.unloadBuffers(&buffers, allocator);

        var loader: zml.io.Loader = try .init(allocator, platform, .{
            .dma_chunks = 32,
            .dma_chunk_size = 256 * zml.MiB,
            .parallelism = 16,
        });
        defer loader.deinit();

        try loader.load(io, Model, &self.inner, &buffers, store, .{ .progress = progress });
        try loader.await(io);

        const took = now.untilNow(io, .awake);
        const total_bytes: u64 = loader.bytes_loaded.raw;
        const bytes_per_sec: u64 = @intFromFloat(@as(f64, @floatFromInt(total_bytes)) / (@as(f64, @floatFromInt(took.nanoseconds)) / std.time.ns_per_s));
        log.info("Loaded weights [{Bi:.2}, {f}, {Bi:.2}/s]", .{ total_bytes, took, bytes_per_sec });

        return buffers;
    }

    pub fn unloadBuffers(self: *const LoadedModel, buffers: *Buffers, allocator: std.mem.Allocator) void {
        _ = self;
        Model.unloadBuffers(buffers, allocator);
    }

    pub fn compile(
        self: *const LoadedModel,
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        backend: zml.attention.Backend,
        meshes: common.Meshes,
        seqlen: usize,
        steering: ?*const zml.glp.Vector,
        capture: ?*zml.glp.capture.Capture,
        progress: *std.Progress.Node,
    ) !inference.CompiledModel {
        const config = self.parsed_config.value();
        const params = inference.CompilationParameters.init(self.inner, config, @intCast(seqlen), backend, meshes, steering);
        return inference.CompiledModel.init(allocator, io, @constCast(platform), self, self.inner, params, steering, capture, progress);
    }

    pub fn glpLimits(self: *const LoadedModel) zml.glp.Limits {
        const config = self.parsed_config.value();
        return .{ .hidden_size = config.hidden_size, .num_layers = config.num_hidden_layers };
    }
};

pub const Buffers = zml.Bufferized(Model);

pub const Model = struct {
    embed_tokens: TokenEmbedding,
    lm_head: LmHead,
    layers: []DecoderLayer,
    num_attention_layers: usize,
    num_conv_layers: usize,

    pub fn init(
        allocator: std.mem.Allocator,
        root_store: zml.io.TensorStore.View,
        config: Config,
        generation: common.GenerationOptions,
        weights_prefix: []const u8,
    ) Model {
        const store = root_store.withPrefix(weights_prefix);
        stdx.debug.assert(config.layer_types.len == config.num_hidden_layers, "Expected layer_types len {} to match num_hidden_layers {}", .{ config.layer_types.len, config.num_hidden_layers });

        const layers = allocator.alloc(DecoderLayer, config.num_hidden_layers) catch unreachable;
        var num_attention_layers: usize = 0;
        var num_conv_layers: usize = 0;
        for (layers, 0..) |*layer, i| {
            const layer_store = store.withPrefix("layers").withLayer(i);
            const kind = DecoderLayer.parseOperatorKind(config.layer_types[i]);
            switch (kind) {
                .conv => num_conv_layers += 1,
                .full_attention, .sliding_attention => num_attention_layers += 1,
            }
            layer.* = DecoderLayer.init(config, layer_store, kind);
        }

        return .{
            .embed_tokens = .init(store.withPrefix("embed_tokens")),
            .lm_head = LmHead.init(store, config, generation.sampling_strategy),
            .layers = layers,
            .num_attention_layers = num_attention_layers,
            .num_conv_layers = num_conv_layers,
        };
    }

    pub fn loadBuffers(
        self: *const Model,
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        store: *zml.io.TensorStore,
        progress: *std.Progress.Node,
    ) !zml.Bufferized(Model) {
        progress.increaseEstimatedTotalItems(store.view().count());
        const now: std.Io.Timestamp = .now(io, .awake);

        var buffers = try zml.mem.bufferize(allocator, Model, self);
        errdefer Model.unloadBuffers(&buffers, allocator);

        var loader: zml.io.Loader = try .init(allocator, platform, .{
            .dma_chunks = 8,
            .dma_chunk_size = 256 * zml.MiB,
            .parallelism = 16,
        });
        defer loader.deinit();

        loader.load(io, Model, self, &buffers, store);
        try loader.await(io);

        const took = now.untilNow(io, .awake);
        const total_bytes: u64 = loader.bytes_loaded.raw;
        const bytes_per_sec: u64 = @intFromFloat(@as(f64, @floatFromInt(total_bytes)) / (@as(f64, @floatFromInt(took.nanoseconds)) / std.time.ns_per_s));
        log.info("Loaded weights [{Bi:.2}, {f}, {Bi:.2}/s]", .{ total_bytes, took, bytes_per_sec });

        return buffers;
    }

    pub fn unloadBuffers(self: *zml.Bufferized(Model), allocator: std.mem.Allocator) void {
        self.embed_tokens.weight.deinit();
        LmHead.unloadBuffers(&self.lm_head);
        for (self.layers) |*layer| {
            DecoderLayer.unloadBuffers(layer);
        }
        allocator.free(self.layers);
    }

    pub fn forward(
        self: Model,
        tokens: zml.Tensor,
        tokens_position_offset: zml.Tensor,
        active_length: zml.Tensor,
        rng: zml.Tensor.Rng,
        cache_: Cache,
        attention_metadata: zml.attention.Metadata,
        attention_parameters: zml.attention.Parameters,
        conv_parameters: ConvParameters,
    ) struct { zml.Tensor, Cache, zml.Tensor.Rng } {
        stdx.debug.assert(tokens.shape().hasTags(.{ .batch, .seq }), "Tokens should have tags {{.batch, .seq}}, got {f}", .{tokens.shape()});

        const embeds = TokenEmbedding.forward(.{
            .embedding = self.embed_tokens,
            .tokens = tokens,
        }).hidden;

        var hidden = embeds;
        var cache = cache_;
        // Incremented by the individual layers.
        var conv_cache_index = zml.Tensor.scalar(@as(u32, 0), .u32);
        var kv_cache_index = zml.Tensor.scalar(@as(u32, 0), .u32);
        for (self.layers) |layer| {
            const result = DecoderLayer.forward(.{
                .layer = layer,
                .hidden = hidden,
                .tokens_position_offset = tokens_position_offset,
                .active_length = active_length,
                .cache = cache,
                .conv_cache_index = conv_cache_index,
                .kv_cache_index = kv_cache_index,
                .attention_metadata = attention_metadata,
                .attention_parameters = attention_parameters,
                .conv_parameters = conv_parameters,
            });
            hidden = result.hidden;
            cache = result.cache;
            conv_cache_index = result.conv_cache_index;
            kv_cache_index = result.kv_cache_index;
        }
        const result = LmHead.forward(.{
            .lm_head = self.lm_head,
            .embed_tokens = self.embed_tokens,
            .hidden = hidden,
            .tokens = tokens,
            .active_length = active_length,
            .rng = rng,
        });
        return .{ result.tokens, cache.reuseBuffer(cache_), result.rng };
    }

    pub fn deinit(self: Model, allocator: std.mem.Allocator) void {
        allocator.free(self.layers);
    }
};

pub const TokenEmbedding = struct {
    weight: zml.Tensor,

    pub const Input = struct {
        embedding: TokenEmbedding,
        tokens: zml.Tensor,
    };

    pub const Output = struct {
        hidden: zml.Tensor,
    };

    pub fn init(store: zml.io.TensorStore.View) TokenEmbedding {
        return .{ .weight = store.createTensor("weight", .{ .voc, .d }, .model, .{ .voc = .replicated, .d = .model }) };
    }

    pub fn forward(input: Input) Output {
        stdx.debug.assert(input.tokens.dtype().isInteger(), "TokenEmbedding expects an integer input, received: {f}", .{input.tokens});
        stdx.debug.assert(input.embedding.weight.rank() == 2, "TokenEmbedding expects it's weight zml.Tensor to be a 2D matrix, got {f}", .{input.embedding.weight});
        return .{ .hidden = input.embedding.weight.gather(.{ .voc = input.tokens }, .{}) };
    }

    pub fn unembed(self: TokenEmbedding, embeds: zml.Tensor) zml.Tensor {
        stdx.debug.assert(embeds.shape().hasTags(.{.d}), "TokenEmbedding expects the input embeds to have a .d tag, got {f}", .{embeds.shape()});
        return self.weight.dot(embeds, .d);
    }
};

pub const LmHead = struct {
    embedding_norm: RmsNorm,
    sampling_strategy: zml.nn.SamplingStrategy,

    pub const Input = struct {
        lm_head: LmHead,
        embed_tokens: TokenEmbedding,
        hidden: zml.Tensor,
        tokens: zml.Tensor,
        active_length: zml.Tensor,
        rng: zml.Tensor.Rng,
    };

    pub const Output = struct {
        tokens: zml.Tensor,
        rng: zml.Tensor.Rng,
    };

    pub fn init(store: zml.io.TensorStore.View, config: Config, sampling_strategy: zml.nn.SamplingStrategy) LmHead {
        return .{
            .embedding_norm = RmsNorm.init(store.withPrefix("embedding_norm"), config.norm_eps, .d),
            .sampling_strategy = sampling_strategy,
        };
    }

    pub fn forward(input: Input) Output {
        const self = input.lm_head;
        const last_index = input.active_length.convert(.i32).addConstant(-1);
        const hidden = input.hidden.slice(.seq, .dyn(last_index, 1));
        const logits = input.embed_tokens.unembed(self.embedding_norm.forward(hidden));
        const new_tokens, const new_rng = zml.nn.sampleTokens(logits, self.sampling_strategy, input.rng);
        const tokens = new_tokens.convert(.u32);
        return .{ .tokens = if (input.tokens.dim(.seq) == 1) tokens.reuseBuffer(input.tokens) else tokens, .rng = new_rng };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(LmHead)) void {
        RmsNorm.unloadBuffers(&self.embedding_norm);
    }
};

pub const OperatorKind = enum { conv, full_attention, sliding_attention };

const Operator = union(enum) { conv: ShortConv, self_attn: Attention };

pub const DecoderLayer = struct {
    operator: Operator,
    operator_norm: RmsNorm,
    ffn_norm: RmsNorm,
    /// LFM3 sandwich norms, applied to the sublayer outputs before the adds.
    post_operator_norm: ?RmsNorm,
    post_ffn_norm: ?RmsNorm,
    feed_forward: Mlp,

    pub const Input = struct {
        layer: DecoderLayer,
        hidden: zml.Tensor,
        tokens_position_offset: zml.Tensor,
        active_length: zml.Tensor,
        cache: Cache,
        conv_cache_index: zml.Tensor,
        kv_cache_index: zml.Tensor,
        attention_metadata: zml.attention.Metadata,
        attention_parameters: zml.attention.Parameters,
        conv_parameters: ConvParameters,
    };

    pub const Output = struct {
        hidden: zml.Tensor,
        cache: Cache,
        conv_cache_index: zml.Tensor,
        kv_cache_index: zml.Tensor,
    };

    pub fn parseOperatorKind(layer_type: []const u8) OperatorKind {
        return std.meta.stringToEnum(OperatorKind, layer_type) orelse {
            stdx.debug.assert(false, "Unsupported layer type {s}", .{layer_type});
            unreachable;
        };
    }

    pub fn operatorKind(self: DecoderLayer) OperatorKind {
        return switch (self.operator) {
            .conv => .conv,
            .self_attn => |attn| if (attn.window != null) .sliding_attention else .full_attention,
        };
    }

    pub fn init(config: Config, store: zml.io.TensorStore.View, kind: OperatorKind) DecoderLayer {
        const operator_norm = RmsNorm.init(store.withPrefix("operator_norm"), config.norm_eps, .d);
        const ffn_norm = RmsNorm.init(store.withPrefix("ffn_norm"), config.norm_eps, .d);
        const post_operator_norm = if (config.use_sandwich_norm)
            RmsNorm.init(store.withPrefix("post_operator_norm"), config.norm_eps, .d)
        else
            null;
        const post_ffn_norm = if (config.use_sandwich_norm)
            RmsNorm.init(store.withPrefix("post_ffn_norm"), config.norm_eps, .d)
        else
            null;
        const feed_forward = Mlp.init(store.withPrefix("feed_forward"));
        const operator: Operator = switch (kind) {
            .conv => .{ .conv = ShortConv.init(config, store.withPrefix("conv")) },
            .full_attention, .sliding_attention => .{
                .self_attn = Attention.init(config, store.withPrefix("self_attn"), kind),
            },
        };

        return .{
            .operator = operator,
            .operator_norm = operator_norm,
            .ffn_norm = ffn_norm,
            .post_operator_norm = post_operator_norm,
            .post_ffn_norm = post_ffn_norm,
            .feed_forward = feed_forward,
        };
    }

    pub fn forward(input: Input) Output {
        const self = input.layer;
        var cache = input.cache;
        var conv_cache_index = input.conv_cache_index;
        var kv_cache_index = input.kv_cache_index;
        const residual = switch (self.operator) {
            .conv => |operator| b: {
                const residual, const updated_conv_cache = operator.forward(
                    self.operator_norm.forward(input.hidden),
                    input.tokens_position_offset,
                    input.active_length,
                    cache.conv,
                    conv_cache_index,
                    input.conv_parameters,
                );
                cache.conv = updated_conv_cache;
                conv_cache_index = conv_cache_index.add(zml.Tensor.scalar(@as(u32, 1), .u32));
                break :b residual;
            },
            .self_attn => |operator| b: {
                const residual, const updated_kv_cache = operator.forward(
                    self.operator_norm.forward(input.hidden),
                    input.tokens_position_offset,
                    cache.kv,
                    kv_cache_index,
                    input.attention_metadata,
                    input.attention_parameters,
                );
                cache.kv = updated_kv_cache;
                kv_cache_index = kv_cache_index.add(zml.Tensor.scalar(@as(u32, 1), .u32));
                break :b residual;
            },
        };

        var operator_output = residual;
        if (self.post_operator_norm) |norm| operator_output = norm.forward(operator_output);
        const x = input.hidden.add(operator_output);

        var ffn_output = self.feed_forward.forward(self.ffn_norm.forward(x));
        if (self.post_ffn_norm) |norm| ffn_output = norm.forward(ffn_output);

        return .{
            .hidden = x.add(ffn_output).reuseBuffer(input.hidden),
            .cache = cache.reuseBuffer(input.cache),
            .conv_cache_index = conv_cache_index.reuseBuffer(input.conv_cache_index),
            .kv_cache_index = kv_cache_index.reuseBuffer(input.kv_cache_index),
        };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(DecoderLayer)) void {
        switch (self.operator) {
            .conv => |*operator| ShortConv.unloadBuffers(operator),
            .self_attn => |*operator| Attention.unloadBuffers(operator),
        }
        RmsNorm.unloadBuffers(&self.operator_norm);
        RmsNorm.unloadBuffers(&self.ffn_norm);
        if (self.post_operator_norm) |*norm| RmsNorm.unloadBuffers(norm);
        if (self.post_ffn_norm) |*norm| RmsNorm.unloadBuffers(norm);
        Mlp.unloadBuffers(&self.feed_forward);
    }
};

pub const ConvParameters = struct { is_prefill: bool };

pub const ShortConv = struct {
    in_proj: Linear,
    out_proj: Linear,
    kernel: zml.Tensor,
    config: Config,

    pub fn init(config: Config, store: zml.io.TensorStore.View) ShortConv {
        stdx.debug.assert(!config.conv_bias, "conv_bias is not supported.", .{});
        return .{
            .in_proj = .init(store.withPrefix("in_proj").createTensor("weight", .{ .out, .d }, .model, .{ .out = .model, .d = .replicated }), null, .d),
            .out_proj = if (store.withPrefix("out_proj").maybeCreateTensor("weight", .{ .out, .d }, .model, .{ .out = .replicated, .d = .model })) |weight|
                .init(weight, null, .d)
            else
                .init(store.withPrefix("o_proj").createTensor("weight", .{ .out, .d }, .model, .{ .out = .replicated, .d = .model }), null, .d),
            .kernel = store.createReplicatedTensor("conv.weight", .{ .out, .in, .kernel_size }),
            .config = config,
        };
    }

    pub fn forward(self: ShortConv, input: zml.Tensor, tokens_position_offset: zml.Tensor, active_length: zml.Tensor, cache_: ConvCache, cache_index: zml.Tensor, parameters: ConvParameters) struct { zml.Tensor, ConvCache } {
        var cache = cache_;
        const BCx = self.in_proj.forward(input.withPartitioning(.model, .{ .d = .replicated }));

        const B, const C, const x = BCx.chunkExact(.d, 3);
        const Bx = B.mul(x);

        const conv_out = if (parameters.is_prefill) b: {
            const active_length_i32 = active_length.convert(.i32);
            const start = active_length_i32.sub(.scalar(self.config.conv_L_cache, .i32)).maximum(.scalar(0, .i32));
            const cache_seq_indices = lkp: {
                const n = active_length_i32.sub(start);
                const left_pad = zml.Tensor.scalar(@as(i32, @intCast(self.config.conv_L_cache)), .i32).sub(n);
                const sh = tokens_position_offset.shape().insert(.last, .{ .seq = self.config.conv_L_cache });
                break :lkp zml.Tensor.iota(sh, .seq).convert(.u32).add(left_pad.convert(.u32).broad(sh)).broad(sh);
            };
            const scatter_data = Bx.slice(.seq, .dyn(start, self.config.conv_L_cache));
            cache.state = cache.state.scatterSlices(.{ .layer = cache_index, .seq = cache_seq_indices }, scatter_data, .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override }).reuseBuffer(cache.state);
            const padding = self.config.conv_L_cache - 1;
            const conv_out_ = zml.Tensor.conv1d(Bx, self.kernel, .{
                .padding = &.{ padding, 0 },
                .input_batch_dimension = Bx.axis(.batch),
                .input_feature_dimension = B.axis(.d),
                .input_spatial_dimensions = Bx.axis(.seq),
                .kernel_output_feature_dimension = self.kernel.axis(.out),
                .kernel_input_feature_dimension = self.kernel.axis(.in),
                .kernel_spatial_dimensions = self.kernel.axis(.kernel_size),
                .output_batch_dimension = Bx.axis(.batch),
                .output_feature_dimension = Bx.axis(.d),
                .output_spatial_dimensions = Bx.axis(.seq),
                .feature_group_count = Bx.dim(.d),
            });
            break :b conv_out_.slice(.seq, .{ .end = Bx.dim(.seq) });
        } else b: {
            // Roll/shift only the row of the layer being updated. Rolling the
            // whole cache here corrupts every layer's history: each layer runs
            // this code in sequence, so a shared roll shifts row N once per
            // preceding layer, and layer 1+ decode against the wrong conv
            // window (observed as a 27% residual divergence at layer 1).
            const seq_index = tokens_position_offset.convert(.u32).clamp(.scalar(@as(u32, 0), .u32), .scalar(self.config.conv_L_cache - 1, .u32));
            const row = cache.state.slice(.layer, .dynSingle(cache_index));
            const row_updated = row.rollRight1d(.seq, -1).scatterSlices(.{ .seq = seq_index }, Bx, .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override });
            cache.state = cache.state.scatterSlices(.{ .layer = cache_index }, row_updated, .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override }).reuseBuffer(cache.state);
            const kernel = self.kernel.squeeze(.in).rename(.{ .out = .d, .kernel_size = .seq });
            const sh = kernel.shape().insert(.last, .{ .batch = tokens_position_offset.dim(.batch) });
            break :b cache.state.slice(.layer, .dynSingle(cache_index)).mul(kernel.broad(sh).transpose(.{ .batch, .seq, .d })).sum(.seq);
        };

        const y = C.mul(conv_out);

        const output = self.out_proj.forward(y);
        return .{ output.reuseBuffer(input), cache.reuseBuffer(cache_) };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(ShortConv)) void {
        Linear.unloadBuffers(&self.in_proj);
        Linear.unloadBuffers(&self.out_proj);
        self.kernel.deinit();
    }
};

pub const Attention = struct {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    /// LFM3 multiplies the attention output by a per-head sigmoid gate.
    gate_proj: ?Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    head_dim: usize,
    num_key_value_groups: usize,
    rope_opts: zml.nn.RopeOpts,
    /// Non-null on `sliding_attention` layers; the stablehlo backend masks to
    /// the window, no other backend supports it.
    window: ?u32,

    pub fn init(config: Config, store: zml.io.TensorStore.View, kind: OperatorKind) Attention {
        const head_dim = config.headDim();
        const num_heads = config.num_attention_heads;
        const num_key_value_groups = config.num_attention_heads / config.num_key_value_heads;
        // LFM2 checkpoints name the per-head norms q_layernorm/k_layernorm,
        // LFM3 names them q_norm/k_norm.
        const q_norm = RmsNorm.maybeInit(store.withPrefix("q_norm"), config.norm_eps, .hd) orelse
            RmsNorm.init(store.withPrefix("q_layernorm"), config.norm_eps, .hd);
        const k_norm = RmsNorm.maybeInit(store.withPrefix("k_norm"), config.norm_eps, .hd) orelse
            RmsNorm.init(store.withPrefix("k_layernorm"), config.norm_eps, .hd);
        const gate_proj: ?Linear = if (store.withPrefix("gate_proj").maybeCreateTensor("weight", .{ .out, .d }, .model, .{ .out = .model, .d = .replicated })) |weight|
            .init(weight, store.withPrefix("gate_proj").maybeCreateTensor("bias", .{.out}, .model, .{ .out = .model }), .d)
        else
            null;

        return .{
            .q_proj = .init(store.withPrefix("q_proj").createTensor("weight", .{ .out, .d }, .model, .{ .out = .model, .d = .replicated }), null, .d),
            .k_proj = .init(store.withPrefix("k_proj").createTensor("weight", .{ .out, .d }, .model, .{ .out = .model, .d = .replicated }), null, .d),
            .v_proj = .init(store.withPrefix("v_proj").createTensor("weight", .{ .out, .d }, .model, .{ .out = .model, .d = .replicated }), null, .d),
            .out_proj = if (store.withPrefix("out_proj").maybeCreateTensor("weight", .{ .out, .d }, .model, .{ .out = .replicated, .d = .model })) |weight|
                .init(weight, null, .d)
            else
                .init(store.withPrefix("o_proj").createTensor("weight", .{ .out, .d }, .model, .{ .out = .replicated, .d = .model }), null, .d),
            .gate_proj = gate_proj,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .num_heads = num_heads,
            .head_dim = head_dim,
            .num_key_value_groups = num_key_value_groups,
            .rope_opts = config.ropeOpts(kind),
            .window = switch (kind) {
                .sliding_attention => config.sliding_window orelse @panic("sliding_attention layer requires sliding_window in config"),
                else => null,
            },
        };
    }

    pub fn forward(
        self: Attention,
        x: zml.Tensor,
        tokens_position_offset: zml.Tensor,
        kv_cache: KvCache,
        cache_index: zml.Tensor,
        attention_metadata: zml.attention.Metadata,
        attention_parameters: zml.attention.Parameters,
    ) struct { zml.Tensor, KvCache } {
        const x_qkv = x.withPartitioning(.model, .{ .d = .replicated });

        var q = self.q_proj.forward(x_qkv).splitAxis(-1, .{ .h = .auto, .hd = self.head_dim });
        var k = self.k_proj.forward(x_qkv).splitAxis(-1, .{ .h = .auto, .hd = self.head_dim });
        var v = self.v_proj.forward(x_qkv).splitAxis(-1, .{ .h = .auto, .hd = self.head_dim });

        q = self.q_norm.forward(q);
        k = self.k_norm.forward(k);

        const token_positions = b: {
            const sh = tokens_position_offset.shape().insert(.last, .{ .seq = x.dim(.seq) });
            break :b zml.Tensor.iota(sh, .seq).convert(.u32).add(tokens_position_offset.broad(sh));
        };

        q = zml.nn.rope(q, token_positions, self.rope_opts);
        k = zml.nn.rope(k, token_positions, self.rope_opts);

        q = q.rename(.{ .seq = .q });
        k = k.rename(.{ .seq = .k });
        v = v.rename(.{ .seq = .k });

        const new_kv_cache = kv_cache.update(k, v, tokens_position_offset, cache_index);
        k = new_kv_cache.keys(cache_index);
        v = new_kv_cache.values(cache_index);

        stdx.debug.assert(q.dim(.batch) == 1, "LFM attention currently expects batch size 1 for flash attention backend, got {}", .{q.dim(.batch)});
        const mesh = zml.Compiler.current().mesh(.model);
        const partitioning: zml.attention.Partitioning = .head(.model);
        const opts: zml.attention.Options = .{ .causal = true, .window = self.window };
        var attn = switch (attention_parameters) {
            .stablehlo => zml.attention.attentionOpts(
                q,
                k,
                v,
                tokens_position_offset,
                attention_metadata,
                attention_parameters,
                opts,
                mesh,
                partitioning,
            ).rename(.{ .q = .seq }),
            else => zml.attention.attentionOpts(
                q.squeeze(.batch),
                k.squeeze(.batch),
                v.squeeze(.batch),
                tokens_position_offset.squeeze(.batch),
                attention_metadata,
                attention_parameters,
                opts,
                mesh,
                partitioning,
            ).rename(.{ .q = .seq })
                .insertAxes(.seq, .{.batch}),
        };

        if (self.gate_proj) |gate_proj| {
            const gate = gate_proj.forward(x_qkv).sigmoid().splitAxis(.d, .{ .h = self.num_heads });
            attn = attn.mul(gate.insertAxes(.last, .{.hd}).broad(attn.shape())).reuseBuffer(attn);
        }

        const merged = attn.merge(.{ .d = .{ .h, .hd } });

        return .{ self.out_proj.forward(merged).reuseBuffer(x), new_kv_cache.reuseBuffer(kv_cache) };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(Attention)) void {
        Linear.unloadBuffers(&self.q_proj);
        Linear.unloadBuffers(&self.k_proj);
        Linear.unloadBuffers(&self.v_proj);
        Linear.unloadBuffers(&self.out_proj);
        if (self.gate_proj) |*gate_proj| Linear.unloadBuffers(gate_proj);
        RmsNorm.unloadBuffers(&self.q_norm);
        RmsNorm.unloadBuffers(&self.k_norm);
    }
};

pub const Cache = struct {
    conv: ConvCache,
    kv: KvCache,

    pub fn initBuffers(self: Cache, allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform) !zml.Bufferized(Cache) {
        return .{ .conv = try self.conv.initBuffers(allocator, io, platform), .kv = try self.kv.initBuffers(io, platform) };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(Cache)) void {
        ConvCache.unloadBuffers(&self.conv);
        KvCache.unloadBuffers(&self.kv);
    }

    pub fn reuseBuffer(self: Cache, other: Cache) Cache {
        return .{ .conv = self.conv.reuseBuffer(other.conv), .kv = self.kv.reuseBuffer(other.kv) };
    }
};

pub const ConvCache = struct {
    state: zml.Tensor,

    pub fn init(shape: zml.Shape) ConvCache {
        return .{ .state = .fromShape(shape) };
    }

    pub fn initBuffers(self: ConvCache, allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform) !zml.Bufferized(ConvCache) {
        const sh = self.state.shape();
        const host = try allocator.alloc(u8, sh.byteSize());
        defer allocator.free(host);
        @memset(host, 0);
        return .{ .state = try zml.Buffer.fromBytes(io, platform, sh, host) };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(ConvCache)) void {
        self.state.deinit();
    }

    pub fn reuseBuffer(self: ConvCache, other: ConvCache) ConvCache {
        return .{ .state = self.state.reuseBuffer(other.state) };
    }
};

pub const KvCache = struct {
    k: zml.Tensor,
    v: zml.Tensor,

    pub fn init(kv_shape: zml.Shape, mesh: *const zml.Mesh) KvCache {
        const sharded_shape = kv_shape.withPartitioning(mesh, .{ .h = .model });
        return .{ .k = .fromShape(sharded_shape), .v = .fromShape(sharded_shape) };
    }

    pub fn initBuffers(self: KvCache, io: std.Io, platform: *const zml.Platform) !zml.Bufferized(KvCache) {
        return .{ .k = try zml.Buffer.uninitialized(io, platform, self.k.shape(), .{}), .v = try zml.Buffer.uninitialized(io, platform, self.v.shape(), .{}) };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(KvCache)) void {
        self.k.deinit();
        self.v.deinit();
    }

    pub fn reuseBuffer(self: KvCache, other: KvCache) KvCache {
        return .{ .k = self.k.reuseBuffer(other.k), .v = self.v.reuseBuffer(other.v) };
    }

    pub fn keys(self: KvCache, cache_index: zml.Tensor) zml.Tensor {
        return self.k.slice(.layer, .dynSingle(cache_index));
    }

    pub fn values(self: KvCache, cache_index: zml.Tensor) zml.Tensor {
        return self.v.slice(.layer, .dynSingle(cache_index));
    }

    pub fn update(self: KvCache, new_k: zml.Tensor, new_v: zml.Tensor, token_position: zml.Tensor, cache_index: zml.Tensor) KvCache {
        const k_shape = self.k.shape().drop(.layer);
        const layer = cache_index.broad(token_position.shape());
        return .{
            .k = self.k.scatterSlices(.{ .layer = layer, .k = token_position }, new_k.transpose(k_shape), .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override }).reuseBuffer(self.k),
            .v = self.v.scatterSlices(.{ .layer = layer, .k = token_position }, new_v.transpose(k_shape), .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override }).reuseBuffer(self.v),
        };
    }
};

pub const Linear = struct {
    weight: zml.Tensor,
    bias: ?zml.Tensor = null,
    in_tag: zml.Shape.Tag,
    out_tag: zml.Shape.Tag,

    pub fn init(weight: zml.Tensor, bias: ?zml.Tensor, tag: anytype) Linear {
        stdx.debug.guard(weight.shape().hasTag(tag) != null, @src());
        const axis = weight.shape().axis(tag);
        const out_tag = weight.shape().tag(1 - axis);
        return .{ .weight = weight, .bias = bias, .in_tag = zml.Shape.toTag(tag), .out_tag = out_tag };
    }

    pub fn unloadBuffers(linear: *zml.Bufferized(Linear)) void {
        linear.weight.deinit();
        if (linear.bias) |*bias| bias.deinit();
    }

    pub fn forward(self: Linear, x: zml.Tensor) zml.Tensor {
        var y = x.dot(self.weight, self.in_tag).renameTag(self.out_tag, self.in_tag);
        return if (self.bias) |bias| y.add(bias.broad(y.shape())).reuseBuffer(x) else y;
    }
};

const Mlp = struct {
    w1: Linear,
    w2: Linear,
    w3: Linear,

    pub fn init(store: zml.io.TensorStore.View) Mlp {
        return .{
            .w1 = .init(store.withPrefix("w1").createTensor("weight", .{ .out, .d }, .model, .{ .out = .model, .d = .replicated }), null, .d),
            .w2 = .init(store.withPrefix("w2").createTensor("weight", .{ .out, .d }, .model, .{ .out = .replicated, .d = .model }), null, .d),
            .w3 = .init(store.withPrefix("w3").createTensor("weight", .{ .out, .d }, .model, .{ .out = .model, .d = .replicated }), null, .d),
        };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(Mlp)) void {
        Linear.unloadBuffers(&self.w1);
        Linear.unloadBuffers(&self.w2);
        Linear.unloadBuffers(&self.w3);
    }

    pub fn forward(self: Mlp, x: zml.Tensor) zml.Tensor {
        return self.w2.forward(self.w1.forward(x).silu().mul(self.w3.forward(x))).reuseBuffer(x);
    }
};

const RmsNorm = struct {
    weight: zml.Tensor,
    eps: f32,
    tag: zml.Shape.Tag,

    pub fn init(store: zml.io.TensorStore.View, eps: f32, tag: anytype) RmsNorm {
        return .{ .weight = store.createReplicatedTensor("weight", .{tag}), .eps = eps, .tag = zml.Shape.toTag(tag) };
    }

    pub fn maybeInit(store: zml.io.TensorStore.View, eps: f32, tag: anytype) ?RmsNorm {
        const weight = store.maybeCreateTensor("weight", .{tag}, .replicated, .{}) orelse return null;
        return .{ .weight = weight, .eps = eps, .tag = zml.Shape.toTag(tag) };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(RmsNorm)) void {
        self.weight.deinit();
    }

    pub fn forward(self: RmsNorm, input: zml.Tensor) zml.Tensor {
        const normalized = zml.nn.rmsNorm(input, self.tag, self.eps);
        return normalized.mul(self.weight.broad(input.shape())).reuseBuffer(input);
    }
};
