# Render time and memory budget (spike, 2026-11-21)

Throwaway prototype (script deleted; numbers kept). Workload: 90 s at 44.1 kHz, 8 mono tracks
(sawtooth with N unison voices -> numba SVF), panned to a stereo bus, 8-line FDN reverb with tail,
x4 oversampled look-ahead limiter, WAV + MP3 (ffmpeg, 192k) + 8 FLAC stems, plus chromadb.
Container: `docker run --memory=512m --memory-swap=512m --cpus=0.1` (swap disabled on purpose, otherwise
Docker Desktop silently swaps and hides the OOM). Image: `producers-copilot` + `pip install chromadb numba`
(chromadb default ONNX embedding model baked in at build time; no network at run time). RSS peak is
`resource.getrusage` ru_maxrss. The DSP is a deliberately cheap proxy for the real instruments, so real
renders will be slower than these numbers; treat them as a floor.

## Results at 0.1 CPU / 512 MB, memory-lean layout (render only, chromadb excluded)

| Stage | full (5 voices, 2.5 s tail) | lite (3 voices, 1.2 s tail) |
|---|---|---|
| numba JIT warmup (cache off) | 34.7 s | 38.5 s |
| osc + SVF, 8 tracks (includes FLAC stem writes) | 32.9 s (12.6 s FLAC) | 31.0 s (13.2 s FLAC) |
| pan -> stereo bus | 0.9 s | 0.7 s |
| FDN reverb (8 lines) | 8.4 s | 8.9 s |
| limiter x4 | 27.7 s | 28.1 s |
| write WAV | 1.3 s | 1.2 s |
| encode MP3 (ffmpeg) | 33.6 s | 32.8 s |
| **Total** | **139.5 s** | **141.2 s** |
| **Peak RSS** | **397 MB** | **397 MB** |

Each cell is a single run; expect about +/-4 s of noise per stage (up to about 8 s on the oscillator stage, seen between repeat runs).

Baseline RSS after importing numpy/scipy/numba/soundfile (before any audio): 159 MB.
Reference at `--cpus=1` (full params): 9.4 s total, so wall time scales about 15x between 1 and 0.1 CPU.
Unison count and reverb tail barely move the total at these sizes: time is dominated by the SVF loop,
limiter, FLAC and MP3 encode, JIT compile, none of which depend on those knobs.

### Memory layout matters (finding)

The naive layout (hold all 8 stems as float32, write FLACs at the end, limiter on whole 4x-oversampled
channels) peaks at 571 MB RSS and is **OOM-killed at 512 MB** without swap (seen at `--cpus=1`, exit
137 during the limiter). The table above used a half-lean layout: each stem was written to FLAC right
after rendering, but the stem buffers stayed referenced until the pan stage, and the limiter ran in 5 s blocks.
What is resident at its 397 MB peak: 159 MB interpreter + imports baseline, about 70 MB numba and
scratch, the 8 held stems (8 x 15.9 MB = 127 MB float32), the stereo bus L and R (2 x 15.9 MB), plus reverb
temporaries. So that table's peak is partly an artifact of keeping the stems.

Re-measured after the fix round with a truly lean layout (stem written to FLAC, folded into L/R with its
pan gain, then deleted; only L, R and one in-flight stem alive; limiter in 5 s blocks; 16-bit output):
**peak 345 MB** for full (345 MB at 0.1 CPU and 1 CPU alike), 340 MB for lite. At that peak the
resident buffers are baseline 159 MB + numba/JIT about 70 MB + L and R (31.8 MB) + reverb mono input, wet L/R
and concatenated copies (about 70 MB at the reverb stage) + the limiter blocks, 4x-oversampled, and the
stacked float32 mix (about 32 MB). **Task 11 should copy this lean layout, not the half-lean one.**
(The chunked limiter in the spike ignores gain state across block seams; fine for timing/memory only.)
The app's own FastAPI imports come on top of the 159 MB baseline, so headroom is roughly 100-150 MB.
Bit depth: WAV and every FLAC were written as 16-bit PCM (`PCM_16`); 24-bit would add ~50% to file
sizes and slightly to encode time (not measured).

## chromadb (default embedding function, 60 short docs, one query)

| Measurement | Value |
|---|---|
| import chromadb | 1.0 s at 1 CPU, 15.8 s at 0.1 CPU; +~0 MB until first use (79 MB process) |
| EphemeralClient + collection | 0.1 s at 1 CPU, 1.4 s at 0.1 CPU; 95 MB |
| add 60 docs in ONE batch, 0.1 CPU / 512 MB | **OOM-killed (exit 137)**; unconstrained peak RSS 556-675 MB |
| add 60 docs in ONE batch, 1 CPU / 1 GB | 46-50 s, peak 556 MB (rss after: 174 MB) |
| add 60 docs in batches of 8, 1 CPU | 64.8 s, peak 337 MB |
| add 60 docs in batches of 8, 0.1 CPU / 512 MB | **674.5 s (11 min)**, peak 330 MB, rss after 190 MB |
| one query, 0.1 CPU | 27.7 s (1.8 s at 1 CPU) |

Effect on RSS: roughly +240 MB peak over the idle chromadb process with batches of 8, and +460 to +580 MB
with one batch of 60. Do not run it in the same process/phase as a render: 397 MB render peak plus
chromadb peak exceeds 512 MB. Embedding is the cost (ONNX model load and inference), not chromadb itself.
Implications: ingestion must be done in small batches (<= 8), in a separate step from rendering, and it
cannot happen inside a single 300 s request at 0.1 CPU (60 docs took 11 min); precompute and ship
embeddings (or a prebuilt index) instead of embedding on the Render box, or use a much lighter embedder.
A query alone (28 s) is affordable only if the model is loaded in a process that is not rendering.

## Decision

The render alone fits: 139.5 s for full at 0.1 CPU, under the 240 s default limit and the 300 s budget,
with a peak of 345 MB (lean layout) to 397 MB (half-lean, as in the first table). About 35 s of that is numba
JIT compile; enabling numba on-disk caching at image build time should remove most of it (not measured).
Because the proxy is cheaper than the real instruments, `full` has about 100 s of slack to absorb that;
this excludes any chromadb import/query cost (see above), which is not budgeted into those 139.5 s.

`lite` as first measured (3 voices, 1.2 s tail) saved nothing, because unison and tail are not where the
time goes. The limiter and the FDN are, so lite also halves the oversampling and the reverb lines
(controller ruling R9). Measured with the lean layout at 0.1 CPU / 512 MB, single runs (stages, s):

| Stage | full (5v, 8 lines, 2.5 s, x4) | lite (3v, 4 lines, 1.2 s, x2) |
|---|---|---|
| numba warmup | 38.8 | 37.1 |
| osc + SVF + FLAC + pan | 40.6 | 33.3 |
| FDN reverb | 11.9 | 6.5 |
| limiter | 30.5 (x4) | 14.9 (x2) |
| WAV | 1.3 | 1.4 |
| MP3 | 37.6 | 36.3 |
| **Total** | **160.7** | **129.5** |
| Peak RSS | 345 MB | 340 MB |

(This full run is about 21 s slower than the 139.5 s above, mainly the oscillator stage, and its FDN and
limiter stages were also slower; treat the difference as run-to-run noise on a shared host.) The reliable
signal: x2 limiter halves its stage (about -16 s) and 4 lines roughly halves the FDN (about -5 s), so lite
saves about 20 s here and does not buy memory. Quality impact of x2 oversampling and 4 lines is not evaluated.

full: unison_voices=5, reverb_lines=8, reverb_max_s=2.5, limiter_oversample=4
lite: unison_voices=3, reverb_lines=4, reverb_max_s=1.2, limiter_oversample=2
default on Render: full

Neither profile exceeds 240 s, so no further cuts are needed for the render. Not solved by profiles:
chromadb embedding (see above) does not fit the box in-process. If `full` later exceeds 240 s with the real
instruments, cut in this order and keep duration last: limiter oversample 4 -> 2, reverb lines 8 -> 4,
unison voices, reverb tail, MP3/FLAC stems, and only then duration.
