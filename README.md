<p align="center">
  <br />
  <img src="assets/electron-mark.png" alt="electron" width="112" />
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/electron-wordmark-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/electron-wordmark-light.png" />
    <img src="assets/electron-wordmark-light.png" alt="electron" width="280" />
  </picture>
</p>

<p align="center">
  restless by nature.<br />
  <sub>pure rust · cpu only · fully offline</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v0.1.2-293FCE?style=flat-square&labelColor=211F1E" alt="v0.1.2" />
  <img src="https://img.shields.io/badge/rust-pure%20rust-293FCE?style=flat-square&labelColor=211F1E" alt="pure rust" />
  <img src="https://img.shields.io/badge/runtime-cpu%20only-293FCE?style=flat-square&labelColor=211F1E" alt="cpu only" />
  <img src="https://img.shields.io/badge/network-fully%20offline-293FCE?style=flat-square&labelColor=211F1E" alt="fully offline" />
  <img src="https://img.shields.io/badge/origin-made%20in%20africa-293FCE?style=flat-square&labelColor=211F1E" alt="made in africa" />
  <img src="https://img.shields.io/badge/license-apache--2.0-293FCE?style=flat-square&labelColor=211F1E" alt="Apache-2.0" />
</p>

<p align="center">
  <a href="https://nama-researchlab.github.io/electron/"><strong>read more on the electron site &rarr; nama-researchlab.github.io/electron</strong></a>
</p>

<br />

## what is the limit?

The processor in a five-year-old laptop? The memory you cannot upgrade? The graphics card you never had, or the connection that drops the moment you actually need an answer?

For a long time, running a model on your own machine meant accepting all of that as a verdict. Install the heavy runtime. Build the environment around it. Pay per token to a cluster across an ocean, and hope the network holds.

Well, the limit is what you make it.

Introducing **electron**, a pure Rust inference engine built in Africa by [Nama Research Lab](https://github.com/Nama-ResearchLab) that runs language models on ordinary CPUs. No cloud, no Python, no PyTorch, and no C++ runtime trailing behind it. Just two dependencies, a model file you bring yourself, and a machine you already own.

<div align="center">
<table>
  <thead>
    <tr>
      <th align="center">checked decode</th>
      <th align="center">faults healed</th>
      <th align="center">kv cache</th>
      <th align="center">dependencies</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>41.52 tok/s</strong></td>
      <td align="center"><strong>100 of 100</strong></td>
      <td align="center"><strong>3.6x smaller</strong></td>
      <td align="center"><strong>2</strong></td>
    </tr>
  </tbody>
</table>
</div>

<p align="center">
  <sub>Gemma-3 270M Q8_0 on an Intel Core i5-8365U. Full measurements below.</sub>
</p>

---

## closing the compute divide

Africa holds roughly 18 to 20% of the world's population, yet accounts for under 1% of global data center capacity and roughly 0.2% of global AI compute (WEF, ADCA), leaving only about 5% of African AI talent with adequate local compute access (UNDP). When intelligence depends on renting distant GPUs, every product inherits foreign dollar pricing, latency, and lock-in.

**electron** is built to route around that divide. Instead of waiting for someone else's datacenter, it runs directly on the CPU hardware already sitting in offices, clinics, classrooms, and homes.

---

## what it powers

**electron** is the local inference engine behind **[Mimi](https://github.com/Nama-ProductLab/Mimi)** and **Nia by ClerQ**, running on-device language workloads without cloud roundtrips.

---

## built for the machine you have

Most local AI still assumes you have room to spare. **electron** assumes the opposite.

Weights map straight from disk with `mmap`, so a model does not have to be copied into heap memory just to exist. The conversation cache compresses to `INT8`, taking a Gemma-3 270M run from `9,216 KB` down to `2,592 KB`. Before anything loads, a memory budget guard checks the model against a peak RSS cap, so you find out it will not fit before the crash, not after it.

It is a small engine, written in Rust, depending only on `memmap2` and `serde_json`. That restraint is not an accident. It is the product.

<p align="center">
  <img src="assets/chart_memory_footprint.png" alt="memory and disk footprint savings on gemma-3 270m" width="760" />
</p>

<p align="center">
  <sub>Compressing KV cache to 8-bit cuts attention memory 3.6x (<code>9,216 KB</code> down to <code>2,592 KB</code>), while uniform block-32 <code>.elp4</code> weights shrink Gemma-3 270M to <code>211.5 MB</code>.</sub>
</p>

---

## it checks itself

A model file can rot quietly. One flipped bit in a stored weight, one damaged scale, and the answers keep coming. They just stop being true.

**electron** is protected by **GenKrypt&trade;** and does not trust its own weights blindly. Every matrix multiply carries an `i64` checksum, with guards on the `f16` scales as well. When a row does not add up, electron recomputes it on the fly and continues before the damage reaches the answer. The technique is called **ABFT**, algorithm-based fault tolerance. The idea is simpler than the name: the math carries its own proof.

We tested it by breaking it on purpose. Across `100` random injected weight and scale faults, electron healed `100`, with `0.00e+00` drift in the result.

Not confident and wrong. Checked, or fixed.

---

## performance, measured in the open

These numbers come from a machine nobody would brag about, which is exactly why we publish them: an `Intel Core i5-8365U`, four cores and eight threads, `AVX2` with `FMA`, `DDR4-2400` memory.

<p align="center">
  <img src="assets/chart_decode_parity.png" alt="gemma-3 270m decode speed with live ABFT" width="760" />
</p>

<p align="center">
  <sub>With live <code>ABFT</code> fault checking turned on, <strong>electron</strong> holds <code>87.2%</code> of C++ <code>llama.cpp Q8_0</code> decode speed (<code>41.52</code> vs <code>47.64 tok/s</code>) on the same machine.</sub>
</p>

### gemma-3 270m, `Q8_0`, four threads, 64 decode tokens across five trials

<div align="center">
<table>
  <thead>
    <tr>
      <th align="left">run</th>
      <th align="center">decode</th>
      <th align="center">p50</th>
      <th align="center">cosine vs fp32</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">raw, <code>fp32</code> kv</td>
      <td align="center"><code>39.97 +- 8.23 tok/s</code></td>
      <td align="center"><code>44.58 tok/s</code></td>
      <td align="center"><code>0.99919</code></td>
    </tr>
    <tr>
      <td align="left">fused <code>ABFT</code>, <code>fp32</code> kv</td>
      <td align="center"><code>41.52 +- 3.82 tok/s</code></td>
      <td align="center"><code>42.37 tok/s</code></td>
      <td align="center"><code>0.99919</code></td>
    </tr>
    <tr>
      <td align="left">fused <code>ABFT</code>, <code>q8</code> kv</td>
      <td align="center"><code>35.50 +- 2.54 tok/s</code></td>
      <td align="center"><code>35.03 tok/s</code></td>
      <td align="center"><code>0.99691</code></td>
    </tr>
    <tr>
      <td align="left"><code>.elp4</code> <code>P4_3</code>, <code>ABFT</code>, <code>q8</code> kv</td>
      <td align="center"><code>18.24 +- 0.99 tok/s</code></td>
      <td align="center"><code>18.65 tok/s</code></td>
      <td align="center"><code>0.94048</code></td>
    </tr>
  </tbody>
</table>
</div>

With fault checking on, **electron** held `87.2%` of C++ `llama.cpp` `Q8_0` speed on the same machine (`47.64 +- 2.61 tok/s`, `build 12651`, `-t 4 -p 16 -n 64 -r 5`). The `.elp4` build of the same model also came in smaller: `211.5 MB` against `241.4 MB` for `Q4_K_M`.

<p align="center">
  <img src="assets/chart_suite_throughput.png" alt="standardized prefill and decode across 3 model families" width="760" />
</p>

<p align="center">
  <sub>Standardized <code>PP512</code> prefill and <code>TG128</code> decode throughput across Gemma-3 (<code>270M</code>, <code>1B</code>), Qwen2.5 (<code>0.5B</code>, <code>1.5B</code>), and BitNet <code>2B</code> ternary models.</sub>
</p>

### standardized bench (`PP512` prefill, `TG128` decode, `ctx=512`, `q8` kv, `WikiText-2 PPL`)

<div align="center">
<table>
  <thead>
    <tr>
      <th align="left">model</th>
      <th align="center">size</th>
      <th align="center"><code>pp512</code></th>
      <th align="center"><code>tg128</code></th>
      <th align="center"><code>ppl</code></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">gemma-3 270m <code>Q8_0</code></td>
      <td align="center"><code>278.0 MB</code></td>
      <td align="center"><code>61.13 tok/s</code></td>
      <td align="center"><code>29.37 tok/s</code></td>
      <td align="center"><code>50.84</code></td>
    </tr>
    <tr>
      <td align="left">gemma-3 270m <code>Q4_K_M</code></td>
      <td align="center"><code>241.4 MB</code></td>
      <td align="center"><code>26.60 tok/s</code></td>
      <td align="center"><code>16.81 tok/s</code></td>
      <td align="center"><code>51.25</code></td>
    </tr>
    <tr>
      <td align="left">gemma-3 270m <code>P4_3</code> <code>.elp4</code></td>
      <td align="center"><code>211.5 MB</code></td>
      <td align="center"><code>34.30 tok/s</code></td>
      <td align="center"><code>15.52 tok/s</code></td>
      <td align="center">-</td>
    </tr>
    <tr>
      <td align="left">qwen2.5 0.5b <code>Q8_0</code></td>
      <td align="center"><code>644.4 MB</code></td>
      <td align="center"><code>27.26 tok/s</code></td>
      <td align="center"><code>16.65 tok/s</code></td>
      <td align="center"><code>14.58</code></td>
    </tr>
    <tr>
      <td align="left">gemma-3 1b <code>Q8_0</code></td>
      <td align="center"><code>1,019.8 MB</code></td>
      <td align="center"><code>23.52 tok/s</code></td>
      <td align="center"><code>9.98 tok/s</code></td>
      <td align="center"><code>28.45</code></td>
    </tr>
    <tr>
      <td align="left">gemma-3 1b <code>Q4_K_M</code></td>
      <td align="center"><code>768.7 MB</code></td>
      <td align="center"><code>10.24 tok/s</code></td>
      <td align="center"><code>6.01 tok/s</code></td>
      <td align="center"><code>27.98</code></td>
    </tr>
    <tr>
      <td align="left">qwen2.5 1.5b <code>Q8_0</code></td>
      <td align="center"><code>1,806.8 MB</code></td>
      <td align="center"><code>14.66 tok/s</code></td>
      <td align="center"><code>7.09 tok/s</code></td>
      <td align="center">-</td>
    </tr>
    <tr>
      <td align="left">bitnet 2b <code>I2_S</code></td>
      <td align="center"><code>1,132.8 MB</code></td>
      <td align="center"><code>20.92 tok/s</code></td>
      <td align="center"><code>11.55 tok/s</code></td>
      <td align="center"><code>12.89</code></td>
    </tr>
  </tbody>
</table>
</div>

Two tables, because they answer two questions. The first is decode speed while the engine checks itself. The second is the standard ruler, so you can measure us against anyone.

---

## the models it carries

- **Gemma-3 (`270M`, `1B`):** `Q8_0` and `Q4_K_M` (including `Q4_K`, `Q6_K`, `Q5_0`, and `Q4_0`), plus our own `.elp4` block-32 base-4 format at `6.5` and `4.5` bits per weight. SentencePiece tokenization in `O(n log n)`.
- **Qwen2 and Qwen2.5 (`0.5B`, `1.5B`):** `Q8_0` with batched prompt prefill in chunks of `256` and prefix `kv` reuse, so a repeated beginning does not have to be computed twice. GPT-2 BPE tokenizer.
- **BitNet b1.58 (`2B` ternary):** `I2_S` weights with `AVX2` ternary kernels, sparse `ReLU^2` feed-forward layers, prompt-lookup decoding (`--pld`), and five-trit packing at `1.60` bits per weight.

Three families, one engine, and no weights bundled in the repository. You bring a `.gguf` or `.elp4` file under that model's own license.

---

## three binaries, one engine

<div align="center">
<table>
  <thead>
    <tr>
      <th align="left">binary</th>
      <th align="left">what it is for</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><code>electron</code></td>
      <td align="left">generate text in the terminal, and run the fault-healing audit</td>
    </tr>
    <tr>
      <td align="left"><code>electron-serve</code></td>
      <td align="left">serve the model locally behind an OpenAI-compatible API</td>
    </tr>
    <tr>
      <td align="left"><code>electron-bench</code></td>
      <td align="left">run the standardized prefill, decode, and perplexity bench</td>
    </tr>
  </tbody>
</table>
</div>

The server speaks the shape your tools already know:

```text
GET  /health
GET  /v1/models
POST /v1/chat/completions
```

Streaming over SSE, or plain JSON. Point your existing client at your own machine, and your prompts stay home.

---

## get started & install

### download packs & package managers (`v0.1.2`)

<div align="center">
<table>
  <thead>
    <tr>
      <th align="left">platform</th>
      <th align="left">package / installer</th>
      <th align="left">manager / one-liner</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><strong>Windows (x86_64)</strong></td>
      <td align="left"><a href="https://github.com/Nama-ResearchLab/electron/releases/latest">NSIS Setup (<code>-setup.exe</code>) &amp; <code>.zip</code></a></td>
      <td align="left"><code>irm https://nama-researchlab.github.io/electron/install.ps1 | iex</code><br /><code>scoop install https://raw.githubusercontent.com/Nama-ResearchLab/electron/main/packaging/scoop/electron.json</code></td>
    </tr>
    <tr>
      <td align="left"><strong>macOS (Apple Silicon &amp; Intel)</strong></td>
      <td align="left"><a href="https://github.com/Nama-ResearchLab/electron/releases/latest">Universal <code>.pkg</code> &amp; <code>.tar.gz</code></a></td>
      <td align="left"><code>curl -fsSL https://nama-researchlab.github.io/electron/install.sh | sh</code><br /><code>brew install --formula https://raw.githubusercontent.com/Nama-ResearchLab/electron/main/packaging/homebrew/electron.rb</code></td>
    </tr>
    <tr>
      <td align="left"><strong>Linux (x86_64 &amp; aarch64)</strong></td>
      <td align="left"><a href="https://github.com/Nama-ResearchLab/electron/releases/latest"><code>.deb</code> &amp; <code>.tar.gz</code></a></td>
      <td align="left"><code>curl -fsSL https://nama-researchlab.github.io/electron/install.sh | sh</code><br /><code>sudo dpkg -i electron_0.1.2_amd64.deb</code></td>
    </tr>
  </tbody>
</table>
</div>

### automatic update & git listener

**electron** includes a built-in, zero-extra-dependency updater that checks `Nama-ResearchLab/electron` for new releases or commits and pulls updates cleanly:

```bash
# check once for a newer GitHub release
electron update --check

# download, SHA-256 verify, and swap binaries in place
electron update

# run as a persistent background update listener (polls every hour and auto-applies)
electron update --watch --apply --interval 3600

# or track git commits directly inside a cloned repo
electron update --git --watch --apply --interval 1800
```

Passing `--watch` to `install.sh` (registers macOS `launchd` or Linux `systemd --user`) or `-Watch` to `install.ps1` (or ticking the listener option in the Windows NSIS installer) starts this listener automatically at login.

### build from source

You need Rust, and a model file. Gemma-3 270M `Q8_0` is the kindest first run.

```bash
git clone https://github.com/Nama-ResearchLab/electron.git
cd electron
cargo build --release
./target/release/electron --help
```

Serve a model locally:

```bash
cargo run --release --bin electron-serve -- /path/to/model.gguf 4737 --threads 4 --kv q8 --abft
```

Do not take the healing on faith, either. Run the audit, inject the faults yourself, then bench **electron** on your machine instead of ours. If your numbers disagree with the ones above, open an issue with the machine, the model, and the exact file. We would rather be corrected than believed.

On the release tree, `cargo check --release --all-targets` passes with zero warnings, and `cargo test --release` passes `24` tests with none failed. The six model-fixture tests skip cleanly when `ELECTRON_Q8_GGUF`, `ELECTRON_QWEN2_GGUF`, or `ELECTRON_ELP4` is unset, rather than pretending to have run.

---

## where it stops, for now

A limit you can see is a limit you can plan around, so here is ours, plainly.

The fast kernels are `x86_64` `AVX2` with `FMA` today. Other CPUs fall back to portable scalar code, which runs correctly and considerably slower. `ARM64` `NEON` is next. Version `0.1.0` is CPU only, with no GPU or WebGPU backend. And `ABFT` guards stored weights and `f16` scales; it does not cover a transient fault inside the CPU itself.

That is the edge of the map. We marked it on purpose.

---

## origin & license

Built in Africa by **Nama Research Lab**.  
Read more on the interactive site: [nama-researchlab.github.io/electron](https://nama-researchlab.github.io/electron/)  
Licensed under the **Apache License 2.0**, see [LICENSE](LICENSE).

Put it on the small machine in the corner. See what wakes up.  
*The limit is what you make it.*
