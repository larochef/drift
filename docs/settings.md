# Settings

The Settings page holds the two things drift needs before it can run anything: a
runtime to run models with, and the tokens some downloads need.

## Runtimes

A runtime is a build of **sd-cpp** (images and videos) or **llama.cpp** (the
assistant). drift downloads and manages these itself, so you never need to install
either tool by hand. Each build comes in three flavours:

- **ROCm** — the AMD GPU build. It needs a matching ROCm library set, which drift
  fetches from AMD as a "TheRock" build and pairs automatically.
- **Vulkan** — works on most GPUs, no extra libraries. The fallback when ROCm
  misbehaves. Flash attention is unavailable here; drift drops the flag and tells you.
- **CPU** — slow, but runs anywhere.

### Adding a runtime

Click **Add a runtime**. The modal has two tabs:

- **Install a runtime** — pick the tool, a release (newest first) and the build.
  For ROCm, also the GPU target (`gfx1151` by default) and the TheRock build: drift
  preselects the version the release was built against and lists every stable
  version if you want to try another. **Install latest** instead installs a
  runtime that follows the newest release; its **Upgrade** button keeps it current.
- **Adopt an existing install** — point drift at a directory that already holds
  `sd-server` or `llama-server`. drift uses those files but never deletes them.

Installs are downloads like any other: progress stays on the page and in the
downloads panel, and two can run at once.

### The runtime list

Each row shows the tool, the build, the release, the paired ROCm version and
whether the build **validated** (drift ran the executable once with its libraries;
a runtime that fails stays listed with the error and cannot be the default). Per row:

- **Set default** — one default per tool. Launching a configuration uses the
  default unless you pick another runtime in the launch control.
- **Upgrade** / **Check for update** — on a latest-tracking runtime. When the new
  release wants a different ROCm version, the row asks which TheRock build to pair.
- **Change ROCm** — re-pair a ROCm runtime with another TheRock build without
  downloading the tool again.
- **Revalidate**, **Delete**. Files shared with another runtime are kept.

Everything unpacks under `~/.cache/drift/runtimes/`, which is safe to delete: it
only costs a re-download.

### drift's own runner

drift is growing its own inference engine for Strix Halo, the **drift runner**.
It speaks llama.cpp's and sd-cpp's languages, so it shows up as two runtimes,
**drift runner (gfx1151)** for chat and **drift runner, images (gfx1151)** for
images. A configuration runs on it when its **Runner** says so, as long as its
architecture lists the drift runner (see [models.md](models.md)).

It ships inside drift rather than being downloaded. **Add a runtime → Install
the drift runner** installs both runtimes, on the ROCm (TheRock) build you pick
as for any ROCm runtime. It is paired against the ROCm its kernels were built
with, and the build is downloaded if needed. **Change ROCm** moves both, and
deleting one deletes both. Each start of drift brings an installed runner up to
the one drift carries, so updating drift updates the runner.

It runs only on a Strix Halo GPU (gfx1151). Elsewhere its validation fails and
says why, and it never launches.

So far it runs dense Qwen 3 models, Qwen 3.5/3.6/3.8 dense or with experts
(such as Qwen 3.8 27B and Qwen 3.6 35B-A3B) and Qwen 3.8 Flash Next. Qwen 3.6 and 3.8 see images when
the configuration has the model's vision checkpoint (its mmproj GGUF): attach
pictures in the assistant or a text project as with llama.cpp. Videos are
refused for now. For Qwen 3.8 Flash Next,
MTP drafting takes the MTP head's own GGUF (the configuration's MTP
checkpoint); past about 2000 tokens of context the runner attends to every
token where the model would pick a selection, as llama.cpp does with the same
files. A model file without an MTP layer (the ROCmFP4 builds of Qwen 3.8 27B
and Qwen 3.6) drafts with an MTP-only GGUF in the MTP checkpoint too. Its
answers follow the exact maths more closely than llama.cpp's: the model's
inputs are never rounded to 8 bits, except for ROCmFP4 weights, which meet
8-bit inputs as in the fork that made the format.

- **Images: Krea 2, FLUX 3 Image Klein, MOSS-Image, ERNIE-Image, MiniMax-H3-Image, FLUX.2 [klein] and [dev], Qwen Image 2.1, HiDream O1,
  Mage-Flow, Nucleus-Image, LLaDA-Image, GRN and PiD; video: MiniMax H3, Wan 2.2 A14B and LTX 2.5.** A second runtime, **drift runner, images (gfx1151)**, runs Krea 2,
  FLUX 3 Image Klein, MOSS-Image, ERNIE-Image, MiniMax-H3-Image, FLUX.2 [klein] 9B, FLUX.2 [dev], Qwen Image 2.1, HiDream O1, Mage-Flow, Nucleus-Image, LLaDA-Image, GRN, PiD 1.5,
  MiniMax H3, Wan 2.2 14B and LTX 2.5 configurations in
  place of sd-cpp: pick
  it in the launch control. It tells them apart by the checkpoint, and reads
  the checkpoints the way sd-cpp does: bare or with ComfyUI's
  `model.diffusion_model.` prefix, and FLUX VAEs under their original or
  diffusers' names (ERNIE-Image's `flux2-vae`, for instance). Flags it has no
  use for, such as `--attn-scale`, are dropped at launch with a note saying
  why, so a configuration made for sd-cpp runs unchanged. `--guidance` is
  used by FLUX.2 [dev] and ignored, with a note, by the other models.
  - **Krea 2** makes a 1024² image in about half sd-cpp's time, LoRAs
    included, and does img2img. It doesn't do reference images, so it is
    not offered for redraws, which need one.
  - **FLUX 3 Image Klein** (the distilled checkpoint at 16 steps without
    CFG, the base one at 50 steps and CFG 4) does text to image, img2img
    with a mask, up to 10 reference images and LoRAs (BFL's or kohya's
    names). A single reference at the output's size is edited in place;
    another is fitted under 4 megapixels, and several each under one. The
    shift is 16 at every size unless `--flow-shift` gives another (as μ).
    Its text encoder is Qwen3-VL-4B and its VAE FLUX.2's. Bounding boxes are
    not read.
  - **MOSS-Image** (SFT or Base, 50 steps at CFG 3) does text to image,
    img2img with a mask and LoRAs (OpenMOSS's or kohya's names). The shift
    is 5 unless `--flow-shift` gives another; with CFG the negative prompt
    runs without block 22, as OpenMOSS's pipeline does. Its text encoder is
    Qwen3.5-9B and its VAE FLUX.2's.
  - **ERNIE-Image** (Turbo at 8 steps without CFG, the full checkpoint at 50
    steps and CFG 4 to 5) does text to image, img2img with a mask and LoRAs
    (diffusers' or kohya's names). It takes no reference images. The shift is
    4 unless `--flow-shift` gives another. Its text encoder is Ministral 3
    3B, as a GGUF or as ComfyUI's safetensors, and its VAE FLUX.2's. Baidu's
    prompt enhancer is not run.
  - **MiniMax-H3-Image** (6 distilled steps at CFG 1) does text to image,
    edits with up to 16 reference images, which the prompt names
    `<Picture 1>`, `<Picture 2>` and so on in the order given, img2img with
    a mask, and LoRAs. It works from 4 megapixels: a smaller size is
    generated on a 4-megapixel canvas at the same aspect and resized back,
    as MiniMax's own pipeline does (sd-cpp generates at the size asked).
    Another step count spreads over the same curve. The **Sampler** field
    offers `lcm`, the default, which adds fresh noise at each step, and
    `euler`, which MiniMax's own pipeline runs: it is harsher and spoils
    small faces and hands. It runs no negative
    prompt and ignores `--flow-shift`. Its text encoder is MiniMax H3's
    Qwen3-VL-32B, whose vision tower reads the references, and its VAE the
    image VAE, not H3's video one. About 12 s a step at 2048², about 17 %
    faster than sd-cpp.
  - **FLUX.2 [klein]** does text to image (about 40% faster than sd-cpp),
    img2img, reference images and LoRAs (ComfyUI's, BFL's or diffusers'
    names), all faster than sd-cpp: about half its time for text to image,
    a third less with a reference. It ignores
    `--flow-shift`, which Klein doesn't use.
  - **FLUX.2 [dev]** does the same as Klein, with its Mistral Small text
    encoder (GGUF) and the distilled guidance (`--guidance`, or the form's
    distilled guidance). LoRAs in kohya's names work too (the SexGod ones,
    for instance). With the Turbo LoRA at 8 steps it takes about as long as
    sd-cpp with its step cache for text to image and a reference (about 3
    and 6½ minutes), and 40% less for img2img.
  - **Qwen Image 2.1** does text to image with real guidance (`--cfg-scale`
    above 1 runs the negative prompt too), img2img and LoRAs (diffusers' or
    ComfyUI's names), in about 60% of sd-cpp's time with guidance and 80%
    with a 4-step turbo LoRA. Its images are RGBA, as the model makes them. It
    edits with reference images when the configuration has Qwen3-VL's vision
    checkpoint (its mmproj): each reference is scaled to about a megapixel,
    read by the text encoder and placed before the image being made. It
    ignores `--flow-shift`: the shift follows the image's size, as in the
    official pipeline.
  - **Mage-Flow** (the 20 and 30 step models and their 4 step Turbos) does text to image, img2img with a
    mask, and LoRAs; the Edit model edits with reference images when the
    configuration has Qwen3-VL's vision checkpoint (its mmproj). A 1024²
    image at 4 steps takes about 5 seconds and an edit with one reference
    about 10, where sd-cpp takes two and a half minutes for the edit; 2048²
    takes about 25 seconds. Each reference is read by the text encoder (its
    longest side held to 384 px) and placed after the image being made at the
    output's size, as in Microsoft's pipeline. The flow shift is 6 unless
    `--flow-shift` says otherwise.
  - **LLaDA-Image** (base and Turbo) runs on the drift runner only, from the
    official files: text to image, editing with one reference image (sides
    multiples of 32), and img2img with a mask. Turbo makes a 1024² image in
    about 18 seconds and an edit in about 45; the base model takes 50 steps
    at CFG 5, about 7 seconds a step. Each model has its own transformer,
    text encoder, QueryFormer and text projection; the SigVQ encoder, which
    reads the picture being edited, and the tokenizer are shared. Turbo's
    flow shift of 3 comes with its stochastic steps, as its scheduler is
    released: without it its edits come out gritty.
  - **GRN** (experimental, the 2B text-to-image model) runs on the drift
    runner only. It does not diffuse: a picture is a grid of bits, all
    predicted again at each of 50 steps while a growing share of them is
    kept; a 1024² image at CFG 3 takes about two and a half minutes. Its
    weights are published as PyTorch pickles, which drift does not read: the
    built-in files are a safetensors conversion of them
    (`drift-generator/grn-safetensor`). Its text encoder is umT5 as a
    safetensors file.
  - **Nucleus-Image** runs on the drift runner only (sd-cpp does not know
    it): text to image and img2img with a mask, from the official 34 GB
    checkpoint in its seven shards, Qwen3-VL-8B and the Qwen Image VAE. It is
    a base model: 50 steps at CFG 4, about 2 minutes 20 for a 1024² image.
    It takes no LoRAs or reference images yet.
  - **HiDream O1** does text to image, img2img and reference images, from
    its one file and its `tokenizer.json`. Each checkpoint samples as
    HiDream's own code does: the Dev one over its distilled timesteps with
    fresh noise each step (`flash`), which is why its images come out
    finished where sd-cpp's look undercooked — a 2048² image in 28 steps
    takes about 2 minutes, 40% less than sd-cpp; the full one with guidance
    (CFG 5) on UniPC steps (`unipc`), 50 of them at flow shift 3. The
    **Sampler** field offers `unipc`, `euler` and `flash`; left on the
    model's default, the checkpoint gets its own.
    - **Reference images** — to edit a picture ("make the jacket red, keep
      everything else") or to compose from several — need Qwen3-VL-8B's
      vision projector in the configuration's optional **llm vision** slot
      (the same file Qwen Image 2.1 edits with). Each reference is read at
      about the output's size when it is alone, smaller as there are more;
      a step then costs about as much as the output and its references
      together, so an edit at 2048² takes two to three times a plain image.
      The output keeps the size you ask for: give it the reference's shape
      to edit without cropping it.
    - **LoRAs** work whoever trained them: Civitai's (ai-toolkit),
      DiffSynth-Studio's, kohya's, and those extracted from a checkpoint
      with ComfyUI. A LoRA trained on the full checkpoint (most of Civitai's)
      belongs on the full one: on Dev its images come out washed out, soft
      and faintly gridded, worse the stronger it is. To keep the Dev speed
      with such a LoRA, run the full checkpoint with the **HiDream O1 Dev
      distillation** LoRA from the catalog beside it: 28 steps at CFG 1.
  - **PiD** upscales 1024 → 4096 in one pass, about 5 minutes, where sd-cpp
    needs nine tiles (its single pass comes out black). All three variants
    run: FLUX.2, FLUX.1 and Qwen Image, each with its own VAE (FLUX.1's takes
    Z-Image's or FLUX.1's `ae`, Qwen Image's the Qwen Image VAE). It is
    distilled for 4 steps and takes no other count.
  - **MiniMax H3** makes videos from text, in a bit less time than sd-cpp
    even though sd-cpp skips about half the steps with its step cache: an
    864 × 480 clip of 56 frames in 20 steps takes under 8 minutes. With
    the configuration's **audio VAE** the videos have their soundtrack
    (32 kHz stereo, about a second to decode); without it they are silent.
    It takes Qwen3's
    `tokenizer.json` as the configuration's **tokenizer** (the text encoder's
    file has none; drift downloads it with the other files — the slot shows
    only when the configuration's runner is the drift runner, and is required
    there), and **ffmpeg**
    installed, which encodes the webm.
  - **Wan 2.2 14B** makes videos from text, and from a first frame with the
    I2V experts, in about half sd-cpp's time. It takes UMT5's
    `tokenizer.json` as the configuration's **tokenizer** (a slot of the drift
    runner only, required there). Unlike sd-cpp, it
    applies the **high-noise CFG scale**: sd-cpp ignores it whenever the
    low-noise CFG is 1, so a configuration that looked right on sd-cpp with
    a high-noise CFG of 3.5 was really running at 1. Step-distilled experts
    (the "fast" finetunes) want 1 on both CFGs and 4 + 4 steps, set on
    their run configuration or on the generation form (**High-noise steps**,
    **High-noise CFG**): the architecture's defaults (CFG 3.5 on both, 10 + 8
    steps, 512 × 512) are the official experts', and at 3.5 a distilled
    finetune's videos come out overcooked and take twice as long. The 5B
    model is not supported yet.
  - **LTX 2.5** makes videos from text with the official distilled files, a
    512 × 512 clip of 57 frames in about 70 seconds. sd-cpp currently crashes
    on these files, so the runner is the way to use them. With the
    configuration's **audio VAE** (the official file, which holds the
    vocoder too) the videos have their soundtrack, 48 kHz stereo, in about
    two seconds; without it they are silent. It reads `--fps` (the frame
    rate is part of what the model sees). ComfyUI's mixed int8 and 4-bit
    checkpoints (the "W4A8" and "INT8 ConvRot" files on Civitai) load too:
    they are read as they are stored, so they take no more memory than
    their file, and are decoded layer by layer as the model runs, for a
    fraction of a second a step.
  - **Masks** (inpainting, with an init image): Krea 2, FLUX.2, Qwen Image
    2.1, Mage-Flow, Nucleus-Image and LLaDA-Image take one; HiDream O1 and GRN
    do not. **None** does hires fix or VAE tiling yet. The runner says so when
    a request asks for what a model does not do.
  - **Images differ from sd-cpp's** for the same seed: the runner follows
    the reference implementation's noise schedule and uses its own random
    numbers.
- **MTP drafting.** With `--spec-type draft-mtp`, a model whose file carries an
  MTP layer drafts `--spec-draft-n-max` tokens per step (2 by default). The
  answer is the same as without drafting, only faster: on Qwen 3.6 35B-A3B
  ROCmFP4, about 110 tokens per second on code and 90 on prose instead of 80
  (2 drafts); on Qwen 3.8
  27B ROCmFP4 with its MTP-only file, 28–34 instead of 13.5 on code and 21 on
  prose (2 to 4 drafts; fewer drafts suit prose); on Qwen 4 35B-A3B
  UD-Q4_K_XL, about 77–80 on code and reasoning and 67–70 on French prose
  instead of 55 (2 drafts; more than 7 drafts no longer give exactly the
  same answer).
- **Prefix cache.** A conversation's next message only runs its new tokens,
  since the earlier ones are kept from the previous reply. When the chat
  template rewrites the last reply (Qwen 3.6 with thinking off), it resumes
  from that reply's start, and images already read are not read again.
- **Refused flags.** It refuses a configuration that asks for what it cannot do
  yet, such as LoRAs, and names what it refused.
- **Accepted flags.** Flags that only change speed, like `-fa`, are accepted.

## Authentication

Some sources need an API token:

- **Civitai** — searching, viewing and downloading account-gated or NSFW models,
  and LoRA and upscaler installs from Civitai.
- **HuggingFace** — downloading gated repositories (for example LTX-2.5 once you
  have accepted its licence on the site).
- **ModelScope** — browsing and downloading your private repositories and
  gated ones. Create an access token (SDK token) in your ModelScope account
  settings. Public repositories work without one, and a wrong token does not
  get in their way.

**Add a token** stores one under a label; several can coexist per provider and
**Make active** picks the one drift sends. Tokens are stored as plain text in
the database, `~/.local/share/drift/drift.db`, which only you can read. Without a saved token drift falls back to the
`CIVITAI_API_TOKEN`, `HF_TOKEN` and `MODELSCOPE_API_TOKEN` environment variables. Listing releases on
GitHub is anonymous unless `GITHUB_TOKEN` is set, which helps against rate limits.

## Prompts

The prompt library: every fixed text drift puts in front of a model, in
variants you can pick where it is used.

- **Assistant system prompts** — chosen in the assistant panel and saved per
  project. drift's helper and the Ideogram 4 caption writer are built in.
- **Redraw restoration prompts** — chosen under Advanced on a redraw. drift
  restoration (the default), skin de-artifacting and women's portrait are
  built in; [gallery.md](gallery.md) says when each fits.
- **Redraw diagnosis prompts** — what the assistant is asked when a redraw
  has it read the picture ([gallery.md](gallery.md), Auto redraw). *drift
  redraw diagnosis* is built in; a variant must keep the answer's JSON shape
  (the cells, the repairs).
- **Edit prompts** — chosen under Advanced on an edit; your instruction
  follows it. *drift seamless edit* is built in.
- **Compaction prompts** — used when a project's conversation is compacted.

Built-ins are read-only and come back on every start. **New prompt** starts
a blank one of that kind; **Duplicate** copies an existing one. Either can be
**Edit**ed or **Delete**d: the label, the text, and for assistant templates
which of drift's additions follow it and whether a proposal is read from
fenced `prompt` blocks or from the last JSON object in the reply. **Show**
unfolds any template's text. See [assistant.md](assistant.md).

See also: [models.md](models.md) for launching on a runtime,
[model-cache.md](model-cache.md) for downloads, [files-and-folders.md](files-and-folders.md).
