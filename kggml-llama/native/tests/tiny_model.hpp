// tiny_model.hpp - writes structurally valid, deterministically initialized GGUF fixtures for the kggml_llama tests.
//
// The text model is a real llama.cpp "llama" architecture (RMSNorm, RoPE, SwiGLU, GQA-capable attention) with a
// 32-wide state, one block and a 288-token SentencePiece vocabulary (<unk>, <s>, </s>, the 256 byte-fallback
// tokens, "▁", a..z, "▁ab" and "▁z"), so it is ~100 KB and a decode runs in microseconds. Its output is meaningless;
// tests use it to drive the real llama.cpp load / decode / sampling / state paths without shipping model weights.
// Everything is generated at test time through the gguf_* API of the :kggml-runtime ggml; nothing is committed.
#pragma once

#include <cstdint>
#include <string>

namespace kggml::test {

constexpr int32_t kTinyVocab = 288;
constexpr int32_t kTinyEmbd = 32;
constexpr int32_t kTinyCtxTrain = 512;
constexpr int32_t kTinyBos = 1;
constexpr int32_t kTinyEos = 2;
constexpr int32_t kTinyByteBase = 3;     // <0x00> .. <0xFF> are ids 3 .. 258
constexpr int32_t kTinySpace = 259;      // "▁"
constexpr int32_t kTinyLetterBase = 260; // "a" .. "z" are ids 260 .. 285
constexpr int32_t kTinySpaceAb = 286;    // "▁ab"
constexpr int32_t kTinySpaceZ = 287;     // "▁z"

// Tiny LLaVA-style ("mlp") vision projector for the tiny model: a 2-block ViT with a 16-wide state over 28x28 images
// in 14x14 patches (so every image becomes 4 embeddings of kTinyEmbd), deterministic weights, ~40 KB.
constexpr int32_t kTinyMmprojImageSize = 28;
constexpr int32_t kTinyMmprojImageTokens = 4;

// Tiny Qwen2-Audio ("qwen2a") projector for the tiny model (#297): a 1-block Whisper encoder with an 8-wide state over 8
// mel bins, then one linear layer to kTinyEmbd. libmtmd's Whisper preprocessor turns 16 kHz mono PCM into 30 s windows
// of 3000 mel frames; the encoder halves them (stride-2 conv) and Qwen2-Audio's average pool halves them again, so
// every started 30 s window becomes kTinyAudioChunkTokens embeddings.
constexpr int32_t kTinyAudioEmbd = 8;
constexpr int32_t kTinyAudioFf = 16;
constexpr int32_t kTinyAudioHeads = 2;
constexpr int32_t kTinyAudioMelBins = 8;
constexpr int32_t kTinyAudioPositions = 1500; // >= the 1500 positions of a 3000-frame window after the stride-2 conv
constexpr int32_t kTinyAudioSampleRate = 16000;
constexpr int32_t kTinyAudioChunkSeconds = 30;
constexpr int32_t kTinyAudioChunkTokens = 750;
constexpr uint32_t kTinyAudioSeed = 0x7F4A7C15u;
constexpr float kTinyAudioScale = 0.25f;
constexpr int64_t kTinyAudioMmprojBytes = 54912;

/// Writes the tiny audio projector to `path` through ggml's gguf_* API (deterministic bytes; ported byte for byte by
/// TinyAudioMmproj.bytes() in kggml-llama-multimodal's commonTest, SHA-256 asserted there). Throws on I/O errors.
/// Layout: GGUF v3, little-endian, alignment 32. KVs, in this order:
///   general.architecture str "clip", general.name str "kggml-tiny-audio-mmproj", general.file_type u32 0,
///   clip.has_audio_encoder bool true, clip.projector_type str "qwen2a", clip.audio.embedding_length u32 8,
///   clip.audio.feed_forward_length u32 16, clip.audio.block_count u32 1, clip.audio.projection_dim u32 32,
///   clip.audio.attention.head_count u32 2, clip.audio.attention.layer_norm_epsilon f32 1e-5,
///   clip.audio.num_mel_bins u32 8.
/// Tensors, all F32, in this order (ggml ne, ne0 first; trailing 1s are not written, so a.conv1d.*.bias has 2 dims):
///   a.conv1d.1.weight [3, 8, 8], a.conv1d.1.bias [1, 8], a.conv1d.2.weight [3, 8, 8], a.conv1d.2.bias [1, 8],
///   a.position_embd.weight [8, 1500], a.blk.0.ln1.weight [8], a.blk.0.ln1.bias [8], a.blk.0.attn_q.weight [8, 8],
///   a.blk.0.attn_q.bias [8], a.blk.0.attn_k.weight [8, 8], a.blk.0.attn_v.weight [8, 8], a.blk.0.attn_v.bias [8],
///   a.blk.0.attn_out.weight [8, 8], a.blk.0.attn_out.bias [8], a.blk.0.ln2.weight [8], a.blk.0.ln2.bias [8],
///   a.blk.0.ffn_up.weight [8, 16], a.blk.0.ffn_up.bias [16], a.blk.0.ffn_down.weight [16, 8],
///   a.blk.0.ffn_down.bias [8], mm.a.fc.weight [8, 32], mm.a.fc.bias [32].
/// Values: ln1.weight and ln2.weight are 1.0f (no draw); every other value, tensor by tensor in that order and element
/// by element in memory order, is the next draw of the tiny model's xorshift stream (Rng in tiny_model.cpp) seeded
/// kTinyAudioSeed, scaled by kTinyAudioScale. Each tensor info is name, u32 n_dims, u64 ne[n_dims], u32 type 0 (F32),
/// u64 offset (into the data section; every tensor's data is zero-padded to 32 bytes, the last one too), and the
/// header (magic, version 3, u64 tensor count 22, u64 KV count 12, KVs, tensor infos) is zero-padded to 32 bytes.
/// kTinyAudioMmprojBytes bytes, SHA-256 c8def02b328da0a9e4a66e2d706dc97749c05009019d89d1419040db9d40425b.
void write_tiny_audio_mmproj(const std::string & path);

/// Path of the tiny audio projector (write_tiny_audio_mmproj()), generated once per test process.
const std::string & tiny_audio_mmproj_path();

/// Path of a tiny vision + audio projector (Qwen2.5-Omni style, test-only, not ported): the tiny vision projector's
/// KVs and tensors (with clip.vision.projector_type instead of clip.projector_type), then clip.has_audio_encoder,
/// clip.audio.projector_type "qwen2a" and the tiny audio projector's audio KVs and tensors. Generated once per process.
const std::string & tiny_omni_mmproj_path();

/// Path of the tiny llama GGUF, generated once per test process under the GoogleTest temp dir.
const std::string & tiny_model_path();

/// Path of the tiny "mlp" projector GGUF (mmproj) matching the tiny model, generated once per test process.
const std::string & tiny_mmproj_path();

/// Path of the tiny vision projector with a Gemma 3 projection (test-only, not ported), whose image tokens libmtmd
/// decodes with non-causal attention: kTinyMmprojImageTokens per image, as tiny_mmproj_path(). Generated once per
/// process.
const std::string & tiny_gemma3_mmproj_path();

/// Path of the tiny vision projector with a Qwen3-VL merger (test-only, not ported): 2x2 patches of 14 pixels per
/// token, two video frames per chunk, 2 frames per second and "<X.X seconds>" timestamps. Generated once per process.
const std::string & tiny_qwen3vl_mmproj_path();

/// The `tokenizer.chat_template` of the tiny chat model (tiny_chat_model_path()): a Jinja template that renders the
/// BOS text, "<role> <content></s>" per message and "assistant " as the generation prompt. Exercises the renderer's
/// BOS stripping (the vocabulary adds BOS) and "</s>" as a parsed control / end-of-generation token.
inline constexpr const char * kTinyChatTemplate =
    "{{ bos_token }}{% for m in messages %}{{ m['role'] }} {{ m['content'] }}</s>{% endfor %}"
    "{% if add_generation_prompt %}assistant {% endif %}";

/// Path of the tiny llama GGUF plus a `tokenizer.chat_template` KV holding kTinyChatTemplate, generated once per test
/// process. Byte layout, for the byte-identical Kotlin port (TinyLlamaModel.bytes(chatTemplate)): exactly the bytes
/// of tiny_model_path() (GGUF v3, little-endian) except that
///   - the header's KV count (u64 at offset 16) is 23 instead of 22;
///   - one KV is appended after the last KV of the plain model (tokenizer.ggml.add_eos_token), before the tensor
///     infos: key as a GGUF string (u64 byte length 23, then "tokenizer.chat_template", no NUL), value type u32 8
///     (GGUF_TYPE_STRING), value as a GGUF string (u64 byte length, then the UTF-8 template bytes, no NUL);
///   - everything after it (tensor infos with the same relative data offsets, zero padding of the header to the
///     32-byte alignment, tensor data each padded to 32 bytes) is shifted, the header padding recomputed for the new
///     header size.
/// 123104 bytes, SHA-256 4ff95d6ab2980ce9e0eef31575ea7b5bea153b856d7321716efd47d795f80c73 (the plain model: 122912
/// bytes, SHA-256 202f373d8244ac6b885fb1717b4e5ade4b66c4f4ee85507594d8f21ace31adbb, unchanged).
const std::string & tiny_chat_model_path();

/// Writes the tiny model with `chat_template` as its `tokenizer.chat_template` and returns the path, which the next
/// call reuses.
std::string write_tiny_chat_model(const std::string & chat_template);

/// Path of the head-32 variant of the tiny model (quantized KV cache tests, #295): exactly the bytes of
/// tiny_model_path() except for three u32 KV values, `llama.attention.head_count` and `head_count_kv` 1 instead of 2
/// and `llama.rope.dimension_count` 32 instead of 16, so its one attention head is 32 wide (a multiple of the 32-value
/// block of the Q8_0 / Q4_0 cache types, which the plain model's 16-wide heads are not). Same size and tensors; ported
/// byte for byte by TinyLlamaModel.bytes(heads = 1): 122912 bytes, SHA-256
/// a127959b221240975a701bc087e80d38f4b4db075833f62680122aecb6442d75. Generated once per test process.
const std::string & tiny_head32_model_path();

/// Draft-model variants of the tiny model (speculative decoding, #299), written by tiny_variant_model_path().
enum class TinyVariant {
    BASE,               // tiny_model_path()
    ALT_WEIGHTS,        // the base model with noise added to its feed-forward weights (blk.0.ffn_gate / _down / _up):
                        // each value plus one draw in [-kTinyAltScale, kTinyAltScale] of the xorshift stream seeded
                        // kTinyAltSeed, so it agrees with the base model on some greedy tokens, not all
    INCOMPATIBLE_VOCAB, // token 260 spelled "A" instead of "a", so the token text check from id 5 on fails
    NON_CAUSAL,         // llama.attention.causal = false (LLM2Vec-style): every token attends to the whole batch
};

/// The xorshift seed and scale of TinyVariant::ALT_WEIGHTS's feed-forward noise.
constexpr uint32_t kTinyAltSeed = 0x85EBCA6Bu;
constexpr float kTinyAltScale = 0.25f;

/// Path of the tiny model `variant`, generated once per test process. Ported byte for byte by
/// TinyLlamaModel.bytes(variant = ...) in kggml-llama's commonTest (SHA-256 asserted in jvmTest).
const std::string & tiny_variant_model_path(TinyVariant variant);

// Tiny Qwen2-architecture model (tiny_qwen2_model_path()): the shape of Qwen2.5-0.5B's attention at a fraction of its
// size: 64-wide heads, grouped-query attention (2 query heads per KV head), Q/K/V biases with a large K bias, NEOX RoPE
// and the output tied to the token embedding; two blocks, F32 weights, the tiny SentencePiece vocabulary.
constexpr int32_t kTinyQwen2Embd = 128;
constexpr int32_t kTinyQwen2Heads = 2;
constexpr int32_t kTinyQwen2HeadsKv = 1;
constexpr int32_t kTinyQwen2Ff = 256;
constexpr int32_t kTinyQwen2Layers = 2;
constexpr int32_t kTinyQwen2CtxTrain = 2048;

/// Path of the tiny Qwen2-architecture GGUF, generated once per test process (flash attention tests, #311).
const std::string & tiny_qwen2_model_path();

// Tiny recurrent model (tiny_mamba_model_path()): one llama.cpp "mamba" block over the tiny model's 32-wide state and
// vocabulary, F32 weights. Its memory (llama_memory_recurrent) keeps one state per sequence, not one per position, so
// it cannot remove the end of a sequence (#388) or shift (#290).
constexpr int32_t kTinyMambaInner = 2 * kTinyEmbd; // llama.cpp supports only an expansion factor of 2
constexpr int32_t kTinyMambaConv = 4;
constexpr int32_t kTinyMambaState = 8;
constexpr int32_t kTinyMambaDtRank = 4;

/// Path of the tiny Mamba-architecture GGUF, generated once per test process (TinyMambaModel.bytes() is its Kotlin
/// port: same KVs, tensors and xorshift stream).
const std::string & tiny_mamba_model_path();

// The tiny rerankers (#416): one block, 32-wide state, the tiny vocabulary, a training context of 64 tokens, F32
// pseudo-random weights and a classification head, so their scores are meaningless but reproducible. Generated, MIT
// (NOTICE); the Kotlin port is TinyRerankerModel.bytes().
constexpr int32_t kTinyRerankCtxTrain = 64;

/// The rerank template of the Qwen3 reranker. The control tokens show that they are parsed.
constexpr const char * kTinyRerankTemplate = "<s>q {query} d {document}</s>";

/// A BERT cross-encoder as converted from bge-reranker and the like: non-causal, absolute positions, one score, neither
/// a pooling type nor labels in the file, pairs as `<s> query </s> </s> document </s>`.
const std::string & tiny_bert_reranker_path();

/// A causal Qwen3 reranker: labels "yes" and "no" (scored with a softmax) and kTinyRerankTemplate.
const std::string & tiny_qwen3_reranker_path();

/// A Jina BERT v2 cross-encoder (as jina-reranker-v1/v2 conversions): like the BERT one, but ALiBi instead of position
/// embeddings and the whole head in the one-output `cls` tensor, without `cls.output`. The
/// embedder is the same model without that head.
const std::string & tiny_jina_reranker_path();
const std::string & tiny_jina_embedder_path();

// Tiny GPT-2 (tiny_gpt2_model_path(), #559): one block, 32-wide state, the tiny vocabulary, F32 pseudo-random weights and
// learned embeddings for 64 absolute positions, the limit of what it can evaluate.
constexpr int32_t kTinyGpt2CtxTrain = 64;

/// Path of the tiny GPT-2 GGUF, generated once per test process (TinyGpt2Model.bytes() is its Kotlin port).
const std::string & tiny_gpt2_model_path();

/// Path of a tiny T5 (encoder-decoder) GGUF: one encoder and one decoder block over the tiny model's 32-wide state and
/// vocabulary, F32 weights. Generated once per test process.
const std::string & tiny_t5_model_path();

/// Variants of the tiny LoRA adapter (write_tiny_lora(), #296).
enum class TinyLora {
    VALID,       // a rank-4 "lora" adapter for the tiny model: blk.0.attn_q / attn_v, adapter.lora.alpha = 8
    WRONG_SHAPE, // VALID, but attn_q's A matrix is 16 wide instead of 32 (llama.cpp's shape check rejects it)
    WRONG_ARCH,  // general.architecture = "gpt2"
    NOT_ADAPTER, // general.type = "model"
    ALORA,       // VALID plus adapter.alora.invocation_tokens = [260, 261] (activated LoRA)
    TRUNCATED,   // the first half of VALID's bytes
};

/// Writes the tiny LoRA adapter `variant` to `path` through ggml's gguf_* API (deterministic bytes; VALID and the
/// header variants are ported byte for byte by TinyLora.bytes() in kggml-llama's commonTest). Throws on I/O errors.
/// Layout: GGUF v3; KVs general.architecture, general.type, adapter.type, adapter.lora.alpha (f32 8), [ALORA: the u32
/// array]; tensors (F32, ne0 first) blk.0.attn_q.weight.lora_a [32|16, 4], .lora_b [4, 32], blk.0.attn_v.weight.lora_a
/// [32, 4], .lora_b [4, 32], drawn in that order from the xorshift stream seeded 0x1F83D9AB, scaled 0.5.
void write_tiny_lora(const std::string & path, TinyLora variant);

/// Path of the tiny LoRA adapter `variant`, generated once per variant and test process.
const std::string & tiny_lora_path(TinyLora variant);

/// The first half of the tiny model's bytes (valid GGUF header, truncated tensor data).
const std::string & truncated_model_path();

/// Path of a file that is not a GGUF file at all (bad magic).
const std::string & garbage_model_path();

} // namespace kggml::test
