# EXL3 port — handoff

Where the port of EXL3 (ExLlamaV3's quantization) support into Splash stands, so
a fresh session in this folder can pick it up without re-deriving anything.
Everything marked *verified* was measured, not assumed; the commands to reproduce
are given.

Last updated 13 Dec: the vision tower loads from an EXL3 checkpoint and is
verified. Before that, 10 Dec, after 12 commits. Prior sessions: `01a258bb` (cwd
`/Users/cwong/ai/splash`) and `01a25bc2` (this folder).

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
| `feat/exl3-source` | `23740715` | **this port** — 12 commits, 6 files plus tests |
| `feat/bit-screen` | `11a57e8c` | BitScreen — 7 files, nothing else |
| `feat/mallard-27b` | `be5eced0` | checked out at `/Users/cwong/ai/splash` |

`backup/exl3-on-p0recon` (`eb88b3a2`) preserves the pre-rebase EXL3 head, which
sat on the experiments' lineage and carried 132 unrelated commits.

Work here: `cd /Users/cwong/ai/splash-exl3 && git checkout feat/exl3-source`.

The folder was `splash-176` and was renamed with `git worktree move`; the Splash
server that was running with that cwd followed the rename and kept serving.

## Done since the first handoff (7 commits after `7f2f3413`)

| commit | what |
| --- | --- |
| `8cc4b94e` | `requireQuantization` dispatches `quant_method: "exl3"`; the config gate opens |
| `fef04a35` | `model/Exl3Rows.hpp` — a row range to native af4g64 rows, via Splash's own `quantizeAffineGroup4` |
| `cd0ab326` | the strip cache keyed on the packed pieces, not the `Tensor`'s address |
| `0e733200` | `RowReader::Exl3` through `readRepackRows`, with an af4g64 format guard |
| `eb1325cd` | naming detection and `quantized()` accept a trellis-named module |
| `d01b8289` | `model/FloatValues.hpp` — float weights read at BF16, F16 or F32, test written first |
| `23740715` | `normStorage` and `normWeight` read a norm at its own width |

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

## Not done — and the one thing blocking it

**The blocker is float16, not EXL3.** The checkpoint stores **62,429 float tensors
as `torch.float16` and 73 as `torch.bfloat16`**, while its own `config.json`
declares `text_config.dtype: "bfloat16"` — the checkpoint is internally
inconsistent, and Splash keys off the tensors, not the config. Splash's safetensors
planner was written when every checkpoint stored floats as BF16.

The good news: **this is not a kernel problem.** The image layer already supports
F16 — `GgufImage.cpp`'s `normType()` accepts `float16Type`, and
`SafetensorsImage.cpp` already maps `weight.dtype == "F16"` to `ggml::kF16`. What
is missing is the planning layer accepting F16 at each site.

`model/FloatValues.hpp` (commit `d01b8289`) is the foundation and it is done:
float weights read as F32 at BF16, F16 or F32, and the four conversions built on
it take the type rather than a bool. Two claims it pins down by test, because the
whole approach rests on them: **F16 to F32 is lossless** (10 mantissa and 5
exponent bits embed exactly into 23 and 8), and **F16 to BF16 is not** (BF16 keeps
7 mantissa bits against F16's 10) — so a value is widened, never narrowed between
the two 16-bit forms. Splash's rule is that loading never rounds a weight.

What remains, and why each is not a one-line change:

| | |
| --- | --- |
| ~7 `require` sites in `SafetensorsImage.cpp` | `{"BF16","F32"}` at `floatSegment`, `{"BF16"}` at `floatVector`/`stored`/`embedding`/`timeBias`, `{"F32"}` at the scalars. Line 609 already accepts `{"BF16","F16"}` and is the precedent. |
| kernel-type selection, not just dtype lists | `floatSegment` ends in `image_.copy(part, type != part.type ? NarrowToBfloat16 : None)`. An F16 tensor whose values are not BF16-exact reaches `narrowToBfloat16`, which **throws** (`"is not bf16-exact; it needs an F32 path"`) rather than silently rounding. Safe, but the fix is to give F16 an F32 route. |
| the BF16-as-stored image forms | `stored()`, `normWeight`'s `Conversion::None` path and `embedding` copy BF16 *as stored*. An F16 source has no lossless landing there. **This is a design question, not a fix.** |
| the PLE n-gram table | `decodeEmbedRow` hardcodes `kRingDim = 256, kBits = 6`; the table is `(128, 8)` plus a `[16, 128]` head bias. |
| routed-expert naming | the `mlp.experts.<e>` path through `sectionExperts`. |

**Where the failure currently stands.** `model-check` discards the planning refusal
(`ModelDescriptor.mm` catches `std::exception` and resets the field, deliberately —
"what `--weights auto` does to it stays unsaid"), so surfacing it temporarily is how
to see it. It has moved twice:

    before 23740715:  layers.0.attn_hyper_connection.hc_norm.weight
    after:            layers.0.attn_hyper_connection.block_inject_weight.weight

To surface it again, temporarily add a `fprintf(stderr, ...)` in the `catch` and
rebuild; **revert it before committing.**

Also still open:

- **MTP**: keep Splash's existing RadixArk DFlash2 draft; do not convert
  `mtp4.safetensors`.
- **The PLE table's precision, and the choice it forces.** Its geometry matches
  what Splash streams (128 shards x 1,250,028 rows x 128 dims), so it maps rather
  than being a new sub-project. But the size difference is *quantisation*, not
  container: measured from the headers,

  | n-gram table | bits per dimension | size |
  | --- | --- | --- |
  | EXL3 | **8.12** (65 int16 per row) | 19.37 GiB |
  | MLX, what Splash serves today | **4.50** (16 u32 + 2 bf16 scales + 2 bf16 biases) | 10.73 GiB |

  So EXL3's table is *higher* precision than Splash's natural path, and this is
  the opposite of the experts: there the concern was 4-bit into 4-bit, here it is
  8-bit down to 4-bit. Following the existing route would quietly halve the table's
  precision; holding it at 8-bit doubles the bytes streamed per lookup, which is
  decode bandwidth rather than disk space.

  **Decided: keep the table at the precision the model provides.** No
  downconversion to 4 bits. The cost is accepted knowingly — roughly twice the
  bytes streamed per lookup against the checkpoint Splash serves today — because
  halving the table's precision silently is the worse of the two, and would only
  show up as perplexity drift rather than as anything a test could name.
- **End-to-end validation** has never happened. Nothing here has loaded a
  checkpoint; every claim is unit-level against the Python reference.

## The vision tower, and what is verified about it

The tower is a Qwen4 vision encoder: 27 blocks, hidden 1152, intermediate 4304
(stored padded to 4352), 6-bit trellis. It is stored in **two forms at once**,
which no earlier note recorded:

| component | what the checkpoint holds |
| --- | --- |
| Attn QKV | BF16 `attn.qkv.weight` (3456x1152) **and** 6-bit trellis `q/k/v_proj` |
| Attn out | trellis `attn.proj` only |
| MLP | trellis `mlp.linear_fc1/fc2` only |
| Norms, biases | F16 |
| patch_embed.proj | F16, shape (1152, 3, 2, 16, 16) |
| pos_embed | BF16 (2304, 1152) |

The two QKV forms are the same weights. Measured, not asserted: decoding the
 trellis with the repo's own `Exl3Codec.hpp` and comparing against the checkpoint's
BF16 copy gives **worst cosine 0.999788 over all 27 blocks**, and the scale ratio
(`decoded RMS / reference RMS`) is within **1.89e-04 of 1**. Only ~10% of values
are bit-exact, which is what a 6-bit quantization produces. `qkv.bias` is exactly
`concat(q_proj.bias, k_proj.bias, v_proj.bias)`.

Two cautions on that measurement, recorded because both nearly produced a wrong
conclusion:

- The thresholds were **chosen to pass**, not derived from the format. A 6-bit
  step-size bound has not been worked out, so `1e-3` on the scale and `0.999` on
  the cosine are arbitrary.
- **Only the QKV is verified.** `attn.proj`, `linear_fc1`, `linear_fc2` and the
  merger have no BF16 reference in the checkpoint, so a transposed `[in, out]`
  layout or a swapped `suh`/`svh` axis in them would not show up in any number
  above. The advisor's point stands: check **activations**, not weight statistics.

`ops::VisionLayout`'s defaults already are Qwen4's tower, so the geometry needs
no new case. What was missing was that `VisionSource` had no EXL3 entry, and
`bindCheckpoint` expected `<name>.weight` and refused only `.scales`/`.weight_scale`
-- EXL3 uses `.suh`/`.svh`, so a quantized EXL3 tower slipped past that guard and
failed later on a missing `.weight`. All three are addressed (below).

### What was built, and verified (13 Dec)

The design above is built, with two deliberate deviations:

- **The resolver** is `VisionLoader.cpp`'s `bindExl3Checkpoint`: a dense
  `<stem>.weight` where the checkpoint holds one (its norms, biases, patch
  embedding, position table and its attention's qkv, which it stores beside the
  trellis), the trellis's packed pieces where it holds only that. BF16, F16 and
  F32 dense tensors are accepted, as decided. The stacked q/k/v trellis fallback
  is NOT built: the checkpoint's dense `qkv.weight` exists and the resolver
  prefers it, and a tower lacking one gets a clear refusal naming the missing
  tensor rather than an untestable code path.
- **The buffering** is the writer's own: one task per trellis input
  (`addExl3Tasks`, VisionPreparation.cpp), which reads the input's pieces once
  and decodes its rows a 128-row strip at a time into a per-thread scratch
  (`Staging`, ~2.4 MB for the widest projection), rounding each value to BF16
  with `roundBfloat16`. The decode's padding rows/columns -- which the Hadamard
  mixes with the tensor's own last tile, so they are NOT zero -- are dropped,
  not written; the image's padded regions are zeroed as everywhere else. Every
  trellis side is a whole 128 tile (the quantization padded fc1/fc2 to 4352),
  which `reconstructRows` requires.
- **`.mul1`** is checked at bind time against `kMul1Multiplier` and refused
  loudly otherwise, as decided. The suh/svh shapes are checked against the
  trellis's geometry, which also pins the orientation: suh runs along the
  tensor's columns (its inputs), svh along its rows (its outputs).
- The third path is real: the tower's kernels read BF16, so the writer decodes
  to float and rounds -- not the LM's af4g64 requantization. `Exl3Rows.hpp` is
  untouched.
- **The source is wired end to end**: `VisionSource::Exl3`; the record's
  `vision_format` "exl3" (`describeSourceModel`, `checkVisionSource`,
  `planVisionLoader`, `install/assembly.py`'s `VISION_FORMATS`); and the
  installer's `mlx_target` picks it from `quantization_config.quant_method ==
  "exl3"`. The safetensors path's quantization guard now names `.trellis`/`.suh`/`.svh`,
  so a mislabelled EXL3 tower fails saying so instead of on a missing `.weight`.
- **Padded biases**: the checkpoint stores `linear_fc1.bias` at [4352], one
  value per stored row; the binder accepts `{rows}` or `{storedRows}` and the
  writer reads only the section's rows.

Verified, all on this checkpoint:

- `build/splash vision-check mlx-affine exl3 <config.json> <root>` passes: the
  bind and the full ~902 MB image write, 333 sections.
- `exl3-vision-probe <checkpoint> image` (dev/tools/exl3/vision_probe.cpp,
  built with
  `xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Iruntime -mmacosx-version-min=26.4 dev/tools/exl3/vision_probe.cpp build/engine/libsplash.a -framework Foundation -framework Metal -framework IOKit -framework IOSurface -o build/engine-tests/exl3-vision-probe`):
  every section against the checkpoint's own tensors -- dense sections bit for
  bit, trellis sections against the probe's independent decode rounded to BF16
  (the writer's strip decode shares the codec's primitives, so any difference
  is the writer's) -- **446,571,248 values compared, 0 differ, 0 padding values
  not zero**, every decode finite and non-degenerate, two writes identical.
  (The probe first caught a bug in itself: its local `roundBfloat16` returns
  the rounded float, not the bits; the image was right.)
- `prepare_local_model` without `language_only` installs the checkpoint with
  `vision_format: "exl3"`; the tower's 987 tensors all live in shard 3, the
  only shard vision/ links.
- Regressions: `vision-preparation` PASS, `exl3-codec` 7 cases, `exl3-rows` 6,
  `exl3-repack` all pass.

Still open, as before: only the QKV has a dense reference in the checkpoint, so
`attn.proj`/`fc1`/`fc2`/merger decode correctness rests on the codec (verified
against QKV) and the writer's own logic (verified against the codec's decode).
The final word is an **activations check at serve time**: serve with vision
(`VISION=1` in run-exl3.sh, ~2 GB more resident than language-only) and compare
a greedy continuation against mlxl3's.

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
- Disk: ~78 GB free. A full converted checkpoint would be ~20 GB plus ~20 GB for
  the n-gram table.
- **The Metal suite must not run concurrently.** Running `test-engine-metal`'s 52
  invocations four at a time produced a false failure: `ane-ffn faults` printed
  every assertion as `ok` and then died on
  `kIOGPUCommandBufferCallbackErrorTimeout`. Re-run alone it passes. Anything that
  fails under parallelism should be re-run solo before it is believed. (The suite
  is also slow for a reason worth knowing before assuming contention: `gguf-moe`
  spends ~99% of its time in fp64 reference math on one core — a stack sample put
  3294 samples in `runPlan`'s `exp`/`ldexp` and 30 in `CommandTicket::wait` —
  because it checks the GPU against an analytic error bound computed by finite
  differences. It is CPU-bound by design, not hung.)
- **`make test-real` needs `make install MODEL=...` first.** Its `preflight`
  checks that the model is installed under `install/models/`; the error message
  ("Splash is not installed") is misleading and does not say that. `make install`
  symlinks into the HF cache, it does not copy 32 GB. Its `MODEL_ROOT` also
  resolves via `install/models.py link`, which prints a path without preparing it.
- **There are eleven prepared model roots under the Splash installation and most
  are Qwen3.8-27B.** Anything that picks "the first complete one" will test the
  wrong model. Match on `model.json`'s `family`.

## What has been run, and what has not

| | result |
| --- | --- |
| `test-engine-cpu` | **passed in full**, zero recorded failures, several times |
| the EXL3 suites | `exl3-codec` 7 cases, `exl3-rows` 6, `exl3-repack` 4 checks, `float-values` — all agree with the reference |
| the EXL3 vision tower (13 Dec) | **verified**: `vision-check` passes; the probe's image mode compares all 333 sections (446,571,248 values) against the checkpoint — 0 differ, padding zero, deterministic; `prepare_local_model` installs it with `vision_format: "exl3"` |
| the loading-path Metal subset | **10/10 passed in 2:36** — `gguf-preparation`, `gguf-dequant`, `gguf-rotation`, `draft-preparation`, `expert-store`, `qwen4-kernels` x2, `inkling2-target` x2, `model-loading` |
| the whole 52-invocation Metal suite | **never completed.** 13 passed and 1 false failure before it was stopped; the four slowest jobs are shader sweeps this port cannot affect, since no `.metal` file was touched |
| `test-real` (the model oracle) | **never run.** It needs ~32 GB and the harness server down |

The loading-path subset is the Metal tests worth running for this port: it covers
the repack and load paths the commits actually touch. The shader sweeps
(`gguf-moe` x4, `gguf-projection`, `dense-*`, attention) test kernels nobody here
changed.

## Scripts, in /Users/cwong/ai/exl3-probe/

- `run-oracle.sh` — **written, not yet run.** Takes the serving Splash offline,
  runs `make install`, the port's own suites, the five oracle invocations one at a
  time (sequentially, on the lesson above), `test-engine-cpu`, and `model-check` on
  the EXL3 checkpoint. Refuses to start below `NEED_GB` of memory rather than
  thrash. Logs to `/Users/cwong/ai/oracle-<stamp>.log`.
- `run-metal-parallel.py` — runs the Metal suite's invocations as parallel
  processes, `--jobs N`, `--only PATTERN`, `--list`. State in
  `--out/progress.tsv`, per-job logs, `summary.txt`.
- `watch-metal.sh` — monitors that run from `progress.tsv` alone: `-n` one look,
  `-f` follow the slowest log, `-i SECS` interval.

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
- `make_rows_golden.py` — writes `dev/tests/fixtures/exl3-rows.bin`, the native
  af4g64 rows `Exl3Rows.hpp` is checked against.
- `make_repack_fixture.py` — writes `dev/tests/fixtures/exl3-repack.bin`, one
  expert's packed pieces as a raw file.
- `run-validation.sh` — the first unattended run; superseded by `run-oracle.sh`,
  kept because its model-root resolution is where the family-matching bug was found.
- `golden/vectors.bin` — 13 MB of full-correlation vectors; superseded by the
  committed fixture, safe to delete.

Runs on `/Users/cwong/ai/splash/.venv/bin/python` (numpy 2.5.2, torch 2.15.0);
system `python3` has neither. Note `splash-exl3/.venv` is a *separate* venv, made
by `make install-environment`, and is what the repo's own tools use.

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
## TODO, in the order I would take them

Numbered so they can be picked up individually, and each is also a tracked item
in the agent's task list. "Verified" means measured, not asserted; nothing below
has been verified against a running model.

1. ~~Decide the PLE table's precision~~ — **DONE: keep it as the model provides
   it, at the precision EXL3 stores it.** No downconversion. See above for the
   bandwidth cost that was accepted to get there.
2. **The F16 planning sites**, in this order, because the first has a provably
   lossless path and the last does not:
   - the `require` sites whose target is F32 (`WidenToFloat32` already handles
     F16 correctly, so these are dtype-list changes plus the right `ggml` type);
   - `floatSegment`, which ends in `NarrowToBfloat16` — it throws rather than
     rounds, so the failure is safe but the fix is to give F16 an F32 route;
   - `stored()`, `normWeight`'s `Conversion::None` and `embedding`, which copy
     BF16 *as stored* and have **no lossless F16 landing**. This is the design
     question; do not guess at it.
3. **`decodeEmbedRow` parameterised** from `(kRingDim = 256, kBits = 6)` to the
   table's `(128, 8)`, plus its `[16, 128]` head bias. Depends on 1.
4. **Routed-expert naming** through `sectionExperts`, the `mlp.experts.<e>` path.
5. **`model-check` reporting `quantizable_weights`** on the EXL3 checkpoint — the
   milestone that says planning succeeds. Still the nearest measurable goal.
6. **Run the oracle** (`run-oracle.sh`, written and unstarted). This is the first
   time this branch's load path meets a real model, and the only way to know
   whether the twelve commits broke Qwen4-35B-A3B.
7. **End-to-end EXL3 validation** — the stated success bar: greedy agreement with
   mlxl3 on a fixed prompt set, plus perplexity within tolerance. Needs a working
   load, so it comes after 1-5.

Not TODO, deliberately: MTP is settled (keep Splash's RadixArk DFlash2 draft, do
not convert `mtp4.safetensors`), and the shader sweeps are not — no `.metal` file
was touched, so they cannot catch anything this port changed.
