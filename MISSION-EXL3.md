# EXL3 port — handoff

Where the port of EXL3 (ExLlamaV3's quantization) support into Splash stands, so
a fresh session in this folder can pick it up without re-deriving anything.
Everything marked *verified* was measured, not assumed; the commands to reproduce
are given.

Last updated 9 Dec. Prior session: `01a258bb` (cwd `/Users/cwong/ai/splash`).

## What this is for

Run `/Users/cwong/models/Qwen4-35B-A3B-exl3-4.17bpw` — Qwen4-35B-A3B (MoE, 35B
total / 3B active) quantized at 4.17 bpw — in Splash, on Apple Silicon.

Decisions already taken, do not relitigate without reason:

- **EXL3 becomes a weight *source*.** Decode its weights and requantize them into
  a native format Splash's kernels already read. No new inference kernels, no
  change to any family's forward pass. Splash loads the EXL3 directory itself.
- **The codec is written from the MIT ExLlamaV3 reference**, not from mlxl3.
  mlxl3 (`/Users/cwong/ai/mlxl3`) is GPL-3.0 since 2026-12-01 and Splash is
  Apache-2.0; ExLlamaV3 (`turboderp-org/exllamav3`) is MIT. mlxl3 was read for
  orientation only. Its pinned ExLlamaV3 commit is
  `ca5270c4b842876ddbe9a28594fbb6eac516cdf2`.
- **Success bar**: agrees with mlxl3 on this checkpoint — greedy agreement on a
  fixed prompt set plus perplexity within tolerance. Not bit-exactness.

## Branches

Each concern is on its own branch off `main`. Cross-checked: no branch carries
another's files.

| branch | head | contents |
| --- | --- | --- |
| `main` | `90755113` | upstream, **tag 1.8.0** |
| `exp/p0-recon` | `447fe911` | the Qwen4-perf experiments, 132 commits past 1.7.6 |
| `feat/exl3-source` | `9a7ef6b5` | **this port** — 6 files, nothing else |
| `feat/bit-screen` | `11a57e8c` | BitScreen — 7 files, nothing else |
| `feat/mallard-27b` | `be5eced0` | checked out at `/Users/cwong/ai/splash` |

`backup/exl3-on-p0recon` (`eb88b3a2`) preserves the pre-rebase EXL3 head, which
sat on the experiments' lineage and carried 132 unrelated commits.

Work here: `cd /Users/cwong/ai/splash-exl3 && git checkout feat/exl3-source`.

The folder was `splash-176` and was renamed with `git worktree move`; the Splash
server that was running with that cwd followed the rename and kept serving.

## Done, and verified

### The format, established from the checkpoint and the MIT source

Per quantized tensor: `trellis`, `suh` [K] f16, `svh` [N] f16, and a scalar
`mul1` int32 marker. All 30,981 quantized entries carry `mul1`, so there is
exactly one codebook. `group_size` does not exist — the scales are rank-1.

    trellis is [K/16, N/16, 16*bits] int16
      gate_proj   [512,2048]  4 bits -> [128,   32,  64]
      down_proj  [2048, 512]  4 bits -> [ 32,  128,  64]   the other orientation
      in_proj_qkv [8192,2048] 8 bits -> [128,  512, 128]
      lm_head  [248320,2048]  5 bits -> [128,15520,  80]

Each 16x16 tile's 256 positions come out of a funnel shift over a ring of
`bits*8` uint32 words, through the mul1 codebook, scattered to row-major by
`tensor_core_perm`. Then per 128x128 tile, with `A = H128/sqrt(128)`:

    W = (A . W_hat . A) * svh[:, row] * suh[None, column]

`suh` runs along K and `svh` along N; their lengths force that and the swap is
not dimensionally possible on a non-square tensor.

**The Hadamard is a storage detail, not a runtime requirement.**
`reconstruct.cu:147` says the reconstruction emits "the ORIGINAL-basis weights,
so the hgemm prefill path can run on the raw input with no standalone
input/output had_r_128 launches." So no rotated-activation architecture is
needed — which is what makes this port small rather than a mlxl3 kernel project.

`embed_tokens` is the one exception: no suh/svh/mul1. Eight rings of 256
positions per 2048-wide row, `1 + 16*6` int16 words each with the ring's f16
scale in word 0 (ExLlamaV3's `ngram_codec` tail-biting ring at row width 256,
K=6), then `H256/16`, then times `signs[g]` — which is exactly ±1.

### The C++ codec — `runtime/model/Exl3Codec.hpp`, tested

`dev/tests/engine/exl3_codec_test.cpp` checks it against a Python reference on
`dev/tests/fixtures/exl3-codec.bin` (660 KB, seven cases: 4-bit experts in each
orientation across two layers, 8-bit linear- and full-attention, the 5-bit head,
the 6-bit token table). All agree to float32 rounding, worst 3.7e-08.

    make build/engine-tests/exl3-codec
    ./build/engine-tests/exl3-codec dev/tests/fixtures/exl3-codec.bin

That test earned its keep: it caught four real bugs, three of which reading the
code would not have — the slab's two dimensions read the other way round (an
out-of-bounds read on any non-square tensor), the within-tile indices
transposed, `reconstruct` rotating into a scratch tile and then scaling the
unrotated one, and the Hadamard scale applied once instead of once per side.

### The requantization cost — measured, and acceptable

The plan requantizes 4-bit EXL3 into a 4-bit native format, so a weight is
quantized twice. That was the largest open risk and it was measured first, with
a transcription of Splash's own `quantizeAffineGroup4`
(`runtime/model/AffineQuant.hpp`) that is **bit-exact against the C++** on 2350
real groups — all scales, biases, 150,400 codes.

| tensor | decode vs its af4g64 round trip | decode vs the MLX 4-bit checkpoint |
| --- | --- | --- |
| gate_proj L0 E7 | corr 0.99512, relRMS 0.0989, 20.1 dB | corr 0.99263, relRMS 0.1215 |
| down_proj L0 E7 | corr 0.99573, relRMS 0.0925, 20.7 dB | corr 0.99636, relRMS 0.0854 |
| gate_proj L39 E255 | corr 0.99530, relRMS 0.0970, 20.3 dB | corr 0.99310, relRMS 0.1175 |

The second quantization costs about 20 dB SQNR, which is *less* than the gap
between two independently chosen 4-bit quantizations of the same weights. So
`af4g64` is adequate and no wider target format is needed.

One subtlety worth keeping: Splash computes in **float32**, and a group whose
bf16 minimum and maximum are equal in magnitude puts `edge/step` on exactly
-7.5. In float64 that rounds to -8; in float32 it lands just short and rounds
to -7, giving the group a different scale. Four groups in 2350 disagreed until
the transcription matched Splash's precision.

### How the format was validated at all

This machine holds an *independent* quantization of the same model:
`unsloth/Qwen4-35B-A3B-MLX-4bit`, `mode: affine, bits: 4, group_size: 64`, with
the same `text_config` architecture keys as the EXL3 checkpoint. Its experts are
fused as `language_model.model.layers.{L}.mlp.switch_mlp.{gate,up,down}_proj`.
Decoding both and correlating settles correctness — ~0.99 is agreement, ~0 means
a wrong layout. No BF16 reference and no mlxl3 build needed.

Worst correlation +0.9926 across every tensor family. Note `switch_mlp.down_proj`
is **5-bit** in that checkpoint and `linear_attn.out_proj` 8-bit, while gate/up
are 4-bit — read the bits from its `config.json`, do not assume.

## Not done

1. **Wire EXL3 into the repack.** Splash's `ModuleNames::Transformers` already
   matches this checkpoint's naming (`model.language_model.*`, per-expert
   `mlp.experts.<e>`), so name mapping exists. What's missing:
   - `readRepackRows`/`readSourceRows` need a `RowReader::Exl3` case. In
     `runtime/model/GgufPreparation.cpp` on `main`: the `enum class RowReader`
     is at :65 and the dispatch switch at :394. Prefer the symbol names to these
     line numbers — they moved once already between 1.7.6 and 1.8.0. Note 1.8.0
     added a `ScaledFloat8` member the 1.7.6 tree did not have.
   - **Do not decode row by row.** The two-sided H128 couples 128 rows and 128
     columns, so back an EXL3 source with a per-source 128-row strip cache
     (~1 MB at K=2048), decode a whole strip's full K width before slicing a
     column window, and drop it once the scan advances.
   - `quantizeRows` already turns BF16 source rows into native `af4g64`, so the
     destination side exists — but `quantizeRows` throws for any format other
     than `GGUF_FMT_AF4G64`, so that check has to widen if `af5g64` is chosen.
   - The checkpoint fingerprint must cover `trellis`+`suh`+`svh` (+`signs`/`mul1`)
     across shards; one logical weight spans several tensors and files.
   - `embed_tokens` goes through `Builder::embedding`, which calls
     `image_.copy(TensorRows)` — **not** a repack (`SafetensorsImage.cpp`, the
     `void embedding(const std::string &module)` method, :344 on `main`). Its
     rings are within a row, so that decode is per-row independent — easier than
     the experts.
2. **The PLE n-gram table.** 20.8 GiB in EXL3 (`exl3_ngram_trellis`, K=8,
   160,000,3584 rows x 128 dims, 128 shards) against 10.73 GiB in the checkpoint
   Splash serves today. It is a separate sub-format and Splash streams it via
   `SparseRowStore`. **The user has said SSD utilisation is not a concern** and
   that performance and accuracy are. Undecided.
3. **MTP**: keep Splash's existing RadixArk DFlash2 draft; do not convert
   `mtp4.safetensors`.
4. **End-to-end validation** — blocked, see below.

## Constraints

- **The Splash server hosting the agent session cannot be stopped casually.** It
  runs `unsloth/Qwen4-35B-A3B-MLX-4bit` on `127.0.0.1:8000`, and an agent
  session is talking to it. Free+inactive memory is ~4.8 GB of 48 GB, and
  Splash's Qwen4 peak is ~32 GiB, so a second 35B instance cannot coexist.
- **The running engine is the prebuilt Homebrew binary from 4 Dec**
  (`/opt/homebrew/Cellar/splash/1.7.6/libexec/engine/splash`), with zero `exl3`
  strings in it. Testing any of this needs an engine **built** from
  `feat/exl3-source`, not a server restarted from another folder.
- The server loads its Python from its cwd. That cwd was renamed under it; the
  folder now holds `main`'s (1.8.0) `server/` while the process loaded an older
  one. Mostly inert — modules are in memory — but a per-request disk read could
  mix versions. It runs `--no-webui`, so `chat.html` is presumably not served.
  Unverified.
- Disk: ~81 GB free. A full converted checkpoint would be ~20 GB plus ~20 GB for
  the n-gram table.

## Scratch, outside any repo

`/Users/cwong/ai/exl3-probe/` — the Python reference and the measurements.
`RESULTS.md` there records the format and the loss numbers.

- `exl3_ref.py` — the decoder: codebook, funnel-shift unpack, tile permutation,
  two-sided Hadamard, reconstruction, safetensors reader.
- `validate_archetypes.py` — all eleven standard archetypes, with the
  correlation harness.
- `probe_embed.py` — the token table's ring sub-format.
- `requant_loss.py` — the af4g64 loss measurement.
- `make_fixture.py` — writes `dev/tests/fixtures/exl3-codec.bin`.
- `golden/vectors.bin` — 13 MB of full-correlation vectors; superseded by the
  committed fixture, safe to delete.

Runs on `/Users/cwong/ai/splash/.venv/bin/python` (numpy 2.5.2, torch 2.15.0);
system `python3` has neither.

The MIT reference is at **`/Users/cwong/ai/exllamav3-ref`**, a clone of
`turboderp-org/exllamav3` checked out at `ca5270c4` (mlxl3's pinned commit).
The files the codec was written from:

    exllamav3/exllamav3_ext/quant/exl3_dq.cuh        the funnel-shift state unpack
    exllamav3/exllamav3_ext/quant/codebook.cuh       decode_3inst<2>, the mul1 codebook
    exllamav3/exllamav3_ext/quant/reconstruct.cu     the reconstruction contract (:147)
    exllamav3/modules/quant/exl3_lib/quantize.py     tensor_core_perm
    exllamav3/modules/quant/exl3_lib/ngram_codec.py  the tail-biting ring

It is MIT; re-clone with
`git clone https://github.com/turboderp-org/exllamav3 && git checkout ca5270c4`.
It was in /tmp until 9 Dec and has been moved here so a reboot cannot take it.