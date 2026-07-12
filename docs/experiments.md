# Experiments

Ad-hoc studies run on top of the main benchmark, all on **qwen3-4b** with the
finance-alpaca dataset. These are single-run explorations (not the 3-seed
benchmark), so read them as directional. The headline benchmark lives in
`comparison.md` and the README.

## 1. Full data vs a 3k subset

Does training on all of finance-alpaca beat the 3k-sample benchmark run?

| Setting | Train examples | Iters | Train time | Tuned test PPL |
|---------|----------------|-------|-----------|----------------|
| 3k subset (benchmark, 3-seed mean) | 2,400 | 120 | ~4 min | 5.45 |
| Full data (1 epoch) | 46,789 | 11,700 | 15.9 h | **4.78** |

- Full data improved tuned perplexity 5.45 to 4.78: a real but **modest ~12%**
  relative gain, for roughly **240x** the training time.
- Diminishing returns: the small-data LoRA already captured most of the benefit.
- Long training on a laptop GPU throttled (throughput fell from ~280 to ~176
  tok/s over the run), so the wall-clock is worse than a short-run extrapolation
  predicts.

## 2. Sequence length (truncation)

Full-data training logged many `sequences longer than 1024 tokens will be
truncated` warnings. Does raising `max_seq_length` help? Controlled at 3k data,
120 iters, batch 2.

| max_seq_length | Tuned test PPL | Train time |
|----------------|----------------|-----------|
| 1024 | 5.635 | 104.8 s |
| 2048 | 5.636 | 105.3 s |

- No difference. At 3k data only ~1 example in 2,400 exceeds 1,024 tokens, so
  there is essentially nothing to truncate.
- Caveat: this tests the wrong scale. Truncation only bites at full data (many
  long examples); proving its effect there would need a full-data run at 2,048
  (~16-32 h), which was not worth it given long examples are a minority.

## 3. Quantization: does the base precision matter for QLoRA?

Same recipe (3k data, 120 iters, batch 2), varying only the base model's
precision. The bf16 base was quantized locally with `mlx_lm convert`.

| Base | Tuned test PPL | Train time | Quantize time | Disk |
|------|----------------|-----------|---------------|------|
| pre-made 4-bit (mlx-community) | 5.635 | 105 s | - | ~2.1 G |
| DIY 4-bit, group 64 | 5.648 | 105 s | ~2 s | 2.1 G |
| DIY 4-bit, group 32 | 5.603 | 119 s | ~2 s | 2.4 G |
| DIY 8-bit, group 64 | **5.440** | 116 s | ~3 s | 4.0 G |
| bf16 (no quant = plain LoRA) | **5.437** | **96 s** | - | ~8 G |

Findings:

- **Pre-made 4-bit equals DIY 4-bit** (5.635 vs 5.648). The mlx-community
  checkpoint is just the bf16 quantized with default settings; doing it yourself
  only costs the bf16 download.
- **Quantization is a few seconds** of compute (post-training round-to-nearest,
  no data, no training). The first "88 s" was mostly finishing the 8 GB download.
- **8-bit already reaches the bf16 ceiling** (5.440 vs 5.437). Going 8-bit to
  full precision buys nothing here; 4-bit costs about 3.5% higher perplexity.
- **bf16 trained fastest (96 s), not slowest.** On Apple Silicon, 4-bit must
  dequantise on every forward pass, and that overhead cancels its benefit when
  the model already fits in memory. So 4-bit's real advantage is **memory
  footprint, not speed** - which is why it is essential for 7-8B models on a
  laptop but offers little for a 4B model with enough RAM.

**Takeaway:** for a 4B model on a machine with enough memory, an 8-bit base is
the sweet spot (best quality, same or better speed than 4-bit). Reserve 4-bit
for memory-constrained cases (larger models).
