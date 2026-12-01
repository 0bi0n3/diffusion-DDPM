# Pretrained text+image DiT candidates for Change Mask prediction

Ticket: #36. Map: #35. Date of survey: 2026-12-01.

## Question

Which open-weight pretrained DiTs that take an image plus text can be adapted to output a Change Map (white boxes on black, 224x400) of the next Step? Hard filter: licence, text+image input, LoRA fits on one A100 80 GB, one job <= 24 h at ~1k samples, evidence for mask-like or layout-like output. Also: text encoder and parameter count.

## Short answer

- No candidate has a primary source that shows mask, segmentation or box-layout output. This column is **unknown for all of them**. It must be tested, not assumed.
- Every candidate fits LoRA on 80 GB by a wide margin, except possibly FLUX.2 [dev] 32B (not measured).
- Licence is the main separator. Qwen-Image-2.1 is research-only. That is fine for a thesis, but it blocks any commercial use.
- Best candidates: FLUX.2 [klein] 4B Base, Qwen-Image-2.1 (already in spec #26), Step1X-Edit v1.2. See ranking.

## Comparison table

"Unk" means no primary source found. Do not read "Unk" as "no".

| Model | Licence | Params | Text encoder | Image+text in | LoRA / training evidence | Mask / layout evidence |
|---|---|---|---|---|---|---|
| Qwen-Image-2.1 | Qwen Research Licence (non-commercial: research or evaluation only) | ~7B generator (32 single-stream DiT layers) | Qwen3-VL 8B (encodes text and condition images) | Yes. Edit with up to 10 reference images | DiffSynth-Studio lists LoRA training scripts. No VRAM figure | Takes masks as edit input (README). Mask output: Unk |
| Qwen-Image-Edit-2511 | Apache 2.0 | 20B | Not on card (Qwen-Image paper: Qwen2.5-VL feeds semantic features) | Yes | 217 community adapters listed. DiffSynth LoRA support for the base edit model: not confirmed. No VRAM figure | Unk |
| FLUX.2 [klein] 4B Base | Apache 2.0 | 4B | Not on 4B card. 9B card says 8B Qwen3 embedder. 4B: Unk | Yes. Single and multi-reference edit | Card calls it "ideal for fine-tuning, LoRA". Links a HF blog on LoRA in under 60 min. Runs in ~13 GB | Unk |
| FLUX.2 [klein] 9B | FLUX Non-Commercial | 9B (step-distilled, 4 steps) | 8B Qwen3 embedder | Yes | Distilled; base variant not checked. ~29 GB to run | Unk |
| FLUX.2 [dev] | FLUX.2-dev Non-Commercial | 32B | Mistral-Small-3.2 24B (per search result, secondary) | Yes | Not measured. Too large to trust without a test | Unk |
| FLUX.1 Kontext [dev] | FLUX.1 [dev] Non-Commercial | 12B | CLIP ViT-L + T5-XXL (diffusers docs, Flux family) | Yes | 246 adapters listed on the card. No guidance | Unk |
| Step1X-Edit (v1.0, v1.1, v1.2) | Apache 2.0 | Not stated on card | "Multimodal LLM" (not named on README or card) | Yes | Official LoRA training, rank 64, batch 1: 29.7-33.8 GB bf16, 19.8-23.6 GB fp8 (512-1024 px) | Unk |
| OmniGen2 | Apache 2.0 | Not stated (README names Qwen-VL-2.5 base; 4B total on HF card) | Qwen2.5-VL (MLLM) | Yes | Training code and FINETUNE.md exist. No LoRA numbers. ~17 GB to run | Unk. No segmentation task listed |
| BAGEL-7B-MoT | Apache 2.0 | 7B active, 14B total (card says 15B on Hub metadata) | Qwen2.5-7B-Instruct LLM + SigLIP; FLUX.1-schnell VAE | Yes | Train script exists. LoRA: not mentioned. Default inference 32 GB+ | Unk |
| HiDream-E1.1 | MIT (code and models). Needs Llama 3.1 licence for the text encoder | 17B | T5-XXL + Llama-3.1-8B-Instruct (HF card) | Yes | LoRA: not mentioned | Unk |

## Per-model notes

### Qwen-Image-2.1
- Open weights released 2026-09-20 on Hugging Face and ModelScope. Official README: ~7B generator, Qwen3-VL 8B encoder, 64-channel RGBA VAE with 16x compression, single and multi-image edit.
- 16x spatial compression matters here. A 224x400 map is only 14x25 latent tokens. Check that thin boxes survive (a risk, untested).
- RGBA output is native. The Change Map is a 1-channel image. It can ride in RGB or alpha. Untested.
- Licence text (Section 1i, 2a, 2b): "Non-Commercial" means "for research or evaluation purposes only". Derivative works are allowed. If outputs are used to train a model that is distributed, show "Built with Qwen" or "Improved using Qwen" (Section 4b). The text does not say if publishing a paper is allowed. Ask the supervisor if this matters.
- Training: DiffSynth-Studio lists LoRA scripts for 2.1 and 2.1-Turbo. It offers CPU offload, NF4/INT8 and FP8 training. It gives no VRAM numbers.
- Spec #26 already plans this model. It is a fair default, not a proven fit.

### FLUX.2 [klein] 4B Base
- Apache 2.0. 4B. Non-distilled, so it suits LoRA. About 13 GB to run.
- Smallest and cheapest. Best licence of the strong editors.
- 4B text encoder is not named on the card I read. The 9B card names an 8B Qwen3 embedder. Check the repo before use.

### Step1X-Edit
- Apache 2.0. Best published training cost: LoRA rank 64 fits 20-34 GB. Fits A100 80 GB with room for batch growth.
- Peak inference 42.5-49.8 GB at bf16 on H800. README recommends 80 GB GPUs.
- Text encoder not named in the README or card. Check the code.
- v1.2 (2025-11-26) adds reasoning edit. Useful for intent text, but this is not tested for masks.

### Qwen-Image-Edit-2511
- Apache 2.0 (clear advantage over 2.1). 20B. LoRA at 20B on 80 GB probably needs fp8 or offload. Not measured. Mark as unknown.
- Text encoder is not on the card. The Qwen-Image paper (arXiv 2508.02324) says the input image goes to Qwen2.5-VL for semantic features.

### FLUX.1 Kontext [dev]
- 12B, non-commercial. CLIP + T5-XXL encoders see only text. The image goes in as extra tokens (paper: sequence concatenation, arXiv 2506.15742). Intent text through T5 is weaker than a VLM encoder for Goal/Subgoal/Action captions. That is a judgement, not a measured fact.

### OmniGen2, BAGEL
- Both Apache 2.0 and both use a Qwen-based LLM backbone, so text understanding is strong.
- BAGEL abstract lists free-form manipulation, future-frame prediction and world navigation. Future-frame prediction is close to our task. No mask output is claimed.
- OmniGen v1 abstract lists "visual-conditional generation". The abstract does not name segmentation or canny. Do not cite it as mask evidence.
- Both have a decoupled design: LLM and diffusion decoder. LoRA recipe is less documented than Step1X-Edit.

### HiDream-E1.1
- MIT licence on the model. Needs Llama 3.1 8B, which has its own gated licence. 17B. No LoRA guidance. Lowest priority.

## Ranking against the filter

Scoring: licence (L), text+image input (I), LoRA fit on A100 80 GB (F), <= 24 h (T), mask evidence (M), encoder (E).

| Rank | Model | Why |
|---|---|---|
| 1 | FLUX.2 [klein] 4B Base | Apache 2.0. Small. Made for LoRA. Many fast runs fit in 24 h. M unknown. |
| 2 | Qwen-Image-2.1 | VLM encoder (Qwen3-VL 8B) reads intent text and frame. ~7B. LoRA scripts exist. Research-only licence. Already in spec #26. Takes masks as input. |
| 3 | Step1X-Edit v1.2 | Apache 2.0. Only candidate with published LoRA memory numbers that fit. MLLM encoder not named. |
| 4 | Qwen-Image-Edit-2511 | Apache 2.0 and strong editor. 20B, so LoRA fit on 80 GB is unmeasured. |
| 5 | BAGEL-7B-MoT | Apache 2.0. Future-frame claim is close. Training recipe and LoRA cost unclear. |
| - | OmniGen2, FLUX.1 Kontext, FLUX.2 klein 9B, FLUX.2 dev, HiDream-E1.1 | Weaker on licence, size, encoder fit or LoRA evidence. |

## Open questions (all unknown, need a test)

1. Can any of these output a clean binary Change Map? No source claims it. A cheap test: overfit a LoRA on 50 Windows and threshold the output at 0.5.
2. Does a 16x (Qwen-Image-2.1) or 8x (FLUX-family) VAE keep thin boxes at 224x400? Test by VAE round-trip of Change Maps. This needs no training.
3. Which VAE channel layout fits a 1-channel map? Test RGB-repeat against RGBA.
4. Exact text encoder for FLUX.2 klein 4B and Step1X-Edit. Read the config files in the repos.
5. Measured LoRA VRAM and time for Qwen-Image-2.1 on A100 80 GB. No source gives it.
6. Does the Qwen Research Licence allow publishing a thesis or paper? The text is silent.

## Sources

Primary (official model cards, repos, papers):
- Qwen-Image-2.1 README: https://raw.githubusercontent.com/QwenLM/Qwen-Image-2.1/main/README.md
- Qwen-Image-2.1 licence: https://raw.githubusercontent.com/QwenLM/Qwen-Image-2.1/main/LICENSE
- Qwen-Image-2.1 model card: https://huggingface.co/Qwen/Qwen-Image-2.1
- Qwen-Image-Edit-2511: https://huggingface.co/Qwen/Qwen-Image-Edit-2511
- Qwen-Image technical report: https://arxiv.org/abs/2508.02324
- DiffSynth-Studio (LoRA training): https://github.com/modelscope/DiffSynth-Studio
- FLUX.1 Kontext [dev]: https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev
- FLUX.1 Kontext paper: https://arxiv.org/abs/2506.15742
- Diffusers Flux docs (encoders): https://huggingface.co/docs/diffusers/main/en/api/pipelines/flux
- BFL flux repo: https://github.com/black-forest-labs/flux
- FLUX.2 [klein] base 4B: https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B
- FLUX.2 [klein] 9B: https://huggingface.co/black-forest-labs/FLUX.2-klein-9B
- FLUX.2 announcement: https://bfl.ai/blog/flux-2
- Step1X-Edit repo: https://github.com/stepfun-ai/Step1X-Edit
- Step1X-Edit card: https://huggingface.co/stepfun-ai/Step1X-Edit
- OmniGen2 repo: https://github.com/VectorSpaceLab/OmniGen2
- OmniGen2 card: https://huggingface.co/OmniGen2/OmniGen2
- OmniGen paper: https://arxiv.org/abs/2409.11340
- BAGEL card: https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT
- BAGEL repo: https://github.com/bytedance-seed/BAGEL
- BAGEL paper: https://arxiv.org/abs/2505.14683
- HiDream-E1 repo: https://github.com/HiDream-ai/HiDream-E1
- HiDream-E1-1 card: https://huggingface.co/HiDream-ai/HiDream-E1-1

Secondary (used only for the FLUX.2 [dev] row; verify before use):
- Web search summary of FLUX.2 [dev] 32B, Mistral encoder and licence split.

Method note: pages were read through a summarising fetch tool, not raw. Values marked "not stated" mean the summary did not find them. Verify any number you rely on at the source.
