/// Query j sees the keys up to token_index + j, as in a decoder. Otherwise every query sees every
/// key, as in an encoder or a diffusion transformer, and token_index is ignored.
causal: bool = true,

/// Local attention window: query `q` sees keys `q - window < k <= q`.
/// Null is full causal attention. Only the stablehlo backend implements it;
/// the flash-attention kernels ignore a window and must not be handed one.
window: ?u32 = null,
