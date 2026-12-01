# How VLM hidden states condition a DiT (ticket #39, map #35)

Question: how do Qwen-Image, MetaQuery, BLIP3-o, Bagel and similar systems join a VLM to a diffusion transformer? Which layers, frozen or tuned, connector type and size, are VLM image tokens passed, and is there any ablation on spatial or layout fidelity?

Method: I read the papers (arXiv PDFs) and the official code. Where the paper is silent I checked the official repo. "Unknown" means I found no primary source that states it. Code was read on 2026-12-01 from the default branches, so it may change later.

## 1. Summary table

| System | VLM | Which hidden states | VLM training | Connector | VLM image tokens given to DiT? | Pixel-level image path |
|---|---|---|---|---|---|---|
| Qwen-Image / Qwen-Image-Edit | Qwen2.5-VL-7B | Last layer, all tokens (system-prompt prefix dropped) | Frozen | No learned refiner or queries; MMDiT input norm + linear only | Edit: yes, ViT-patch tokens of the input image are in the text stream | Edit: VAE latent of input image, concatenated with noisy latent in the image stream |
| MetaQuery | LLaVA-OV-0.5B, Qwen2.5-VL-3B, Qwen2.5-VL-7B | Outputs at N learnable query positions (N=64 in ablations, 256 final) | Frozen | 24-layer bidirectional transformer encoder, then a linear projection (Enc-Proj), 316M params in the ablation | Yes: the VLM reads the image; queries attend to it. DiT only sees the query outputs | None in the editing demo; VLM path only. Detail beyond that: unknown |
| BLIP3-o | Qwen2.5-VL-7B (8B model), 3B (4B model) | Outputs at learnable query positions. Layer and N: unknown | Frozen (sequential training) | The DiT itself is the connector: Lumina-Next Next-DiT, 1.4B trainable params, predicts CLIP features | Text-to-image only in the paper; editing is future work | None. It generates CLIP features, then a separate decoder makes pixels |
| Bagel | Qwen2.5 LLM + SigLIP2 ViT (own model) | Not a join. One transformer, shared self-attention at every layer | Full training (all but the VAE) | None. MoT: understanding expert for text and ViT tokens, generation expert for VAE tokens | Yes: ViT tokens and clean VAE tokens in one sequence | Clean VAE tokens in the same sequence |
| UniWorld-V1 | Qwen2.5-VL-7B | Not stated in paper. Unknown | Frozen | MLP from VLM to FLUX text branch, trained in stage 1 (size unknown) | The reference image goes through the VLM, and the VLM output is concatenated with SigLIP features | SigLIP2 features (not VAE) |
| OmniGen2 | Qwen2.5-VL-3B | Final layer, text-token states only, variable length | Frozen for most of training | Two-layer transformer refiner (Lumina-Image-2.0 block) aligns VLM states, VAE features and noisy latents | No. Paper says only text-token states are used | Flux-VAE latents of reference images |
| Step1X-Edit | Qwen2.5-VL (7B in code) | Last layer (`hidden_states[-1]`), prefix tokens dropped | Not stated in the paper. Paper says it trains connector and DiT; I read this as frozen, but it is not explicit | Token refiner (lightweight) plus a mean-pooled, linearly projected global vector. Size: unknown | Yes: instruction and image go through one VLM forward pass, only the prefix is dropped | VAE latent tokens of reference, concatenated to noisy tokens |

## 2. Per system

### Qwen-Image and Qwen-Image-Edit

- Source: Qwen-Image technical report, https://arxiv.org/abs/2508.02324 (PDF https://arxiv.org/pdf/2508.02324). Code: `pipeline_qwenimage_edit.py` in diffusers, https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/qwenimage/pipeline_qwenimage_edit.py
- VLM: Qwen2.5-VL, 7B total (Table 1: ViT 32 layers, LLM 28 layers). The paper says "frozen Qwen2.5-VL" for the input representation.
- Layer: "we utilize the latent of the last layer's hidden state from Qwen2.5-VL language model backbone" (Sec 2.2). The diffusers code does `outputs.hidden_states[-1]` and drops the first 64 template tokens (`prompt_template_encode_start_idx = 64`).
- Prompt: a system prompt is wrapped around the user text. For T2I it says "Describe the image by detailing the color, quantity, text, shape, size, texture, spatial relationships of the objects and background". A separate system prompt exists for text-plus-image input.
- Connector: none that is learned in a separate module. The MMDiT is 20B, 60 layers. Figure 4 text shows RMSNorm and Linear on the condition input. Treat this as "input projection only".
- Image tokens (Qwen-Image-Edit, Sec 4.3): "visual patches extracted from the user-provided image are encoded by a Vision Transformer (ViT) and concatenated with text tokens", and go into the text stream. The VAE latent of the input image is also concatenated with the noisy latent in the image stream. MSRoPE gets an extra frame dimension to tell images apart.
- Ablation: only a sentence, no numbers. "Empirically, we find that providing the visual semantic embeddings from the MLLM enables better instruction following, while introducing pixel-level VAE embeddings further enhances the model's ability to preserve visual fidelity and maintain structural consistency." So: VLM tokens give instruction following, VAE tokens give layout and structure fidelity. No table.

### MetaQuery

- Source: https://arxiv.org/abs/2504.06256 (PDF https://arxiv.org/pdf/2504.06256)
- VLM: LLaVA-OneVision-0.5B (ablations), Qwen2.5-VL 3B (L) and 7B (XL). Frozen. Diffusion heads: Sana-0.6B or 1.6B, Stable Diffusion 1.5.
- Which states: the VLM output at the positions of N learnable queries appended to the input. The paper contrasts this with "LLM last layer embedding of input tokens". It does not state a layer index for the query outputs. Layer: unknown, assumed final layer.
- Attention: causal masking for the whole sequence, no special full attention for the queries.
- Connector: transformer with Qwen2.5 architecture, bidirectional attention. Table 3 (LLaVA-OV-0.5B + Sana-0.6B): Enc-Proj 24 layers, dim 896, 316M params gives GenEval 0.56, DPG 75.35. Proj-Enc 24 layers, 2304 dim, 2046M params gives GenEval 0.51. Enc-Proj 6 layers, 84M params gives GenEval 0.49. Encode first at the VLM width, then project to the DiT width.
- Number of tokens: N=64 for ablations, N=256 for final models. Fig. 2: "visual quality begins to converge after 64 tokens, while more tokens consistently yield better prompt alignment", and for image reconstruction "more tokens consistently improve the quality".
- Table 1 (condition type, same setup): last-layer token embeddings FID 7.49 / GenEval 0.55 / DPG 78.41. Random queries (N=64) 0.35 / 54.81. Learnable N=64 0.56 / 75.35. Learnable N=512 0.56 / 78.43.
- Table 2 (tuning): frozen MLLM, frozen DiT 0.56 / 75.35. Tune MLLM only 0.58 / 78.97. Frozen MLLM with trainable DiT 0.61 / 76.66. End-to-end 0.61 / 79.39. So freezing the VLM costs little on prompt alignment.
- Image tokens: the VLM sees the input image (image reconstruction, editing, subject-driven generation). The DiT sees only query outputs. Editing is shown only as a small qualitative demo (1,000 steps on public edit data, Sec 5.3).
- Spatial or layout ablation: none dedicated. GenEval overall includes position and counting but the paper does not split them out in the ablation.

### BLIP3-o

- Source: https://arxiv.org/abs/2505.09568 (PDF https://arxiv.org/pdf/2505.09568)
- VLM: Qwen2.5-VL-7B-Instruct (8B model) or 3B (4B model). The 7B backbone is frozen; the paper says only the diffusion transformer trains (1.4B params).
- Mechanism: a learnable query vector Q is appended to the prompt embeddings. The AR model's output at Q is the visual feature. The DiT is a Lumina-Next Next-DiT. It does not generate VAE latents. It generates 64 CLIP image tokens, and a second diffusion decoder turns CLIP features into pixels.
- Layer and number of queries: not stated. Unknown.
- Ablations (Fig. 4, small Llama-3.2-1B model, 25M samples, only plotted): CLIP + flow matching gives the best GenEval and DPG-Bench. VAE + flow matching gives the best FID. Joint versus sequential training: discussed in words, no numbers. They chose sequential with a frozen backbone.
- Editing: not in the paper; listed as future work.

### Bagel

- Source: https://arxiv.org/abs/2505.14683 (PDF https://arxiv.org/pdf/2505.14683)
- This is not a "frozen VLM plus connector" system. It is one Mixture-of-Transformers with two experts that share self-attention at every layer. Initialised from Qwen2.5 LLM. ViT is SigLIP2-so400m/14 with a two-layer MLP into the LLM. Generation uses the Flux VAE (frozen). In the pre-training stage everything except the VAE trains.
- Token routing: text and ViT tokens go through the understanding expert. VAE tokens go through the generation expert. Noised VAE tokens, clean VAE tokens and ViT tokens are all in the sequence.
- Ablation 1 (1.5B LLM, Fig. 3): MoT beats dense and MoE on generation MSE loss, with the largest gap on generation. All three have equal FLOPs.
- Ablation 2 (Fig. 7): VAE+ViT context beats VAE only on editing, "especially in Intelligent Editing". Removing ViT tokens "has minimal impact on GEdit-Bench but causes a 16% drop in Intelligent Edit". This is the clearest evidence in this set that VLM-side image tokens help instruction following and reasoning rather than pixel fidelity.

### UniWorld-V1

- Source: https://arxiv.org/abs/2506.03147 (PDF https://arxiv.org/pdf/2506.03147)
- VLM: Qwen2.5-VL-7B, frozen. DiT: FLUX. SigLIP2-so400m/14 at 512 px replaces the VAE as the low-level reference signal. The reference image goes to both the VLM and SigLIP, and the outputs are concatenated into FLUX's text branch.
- Stage 1: only the MLP from VLM to FLUX trains, aligning VLM features to T5 features (T5 optional and not recommended early). Stage 2: FLUX image branch unfrozen, text branch frozen, SigLIP MLP from FLUX-Redux used.
- Layer and MLP size: not stated. Unknown.
- Useful negative result: using Qwen2.5-VL's image-token outputs directly as the reference-image control signal gave poor consistency between generated and reference images. They say VLM training needs global and local information, and the capacity does not keep low-level control signals. Also DINOv2 and RADIO v2.5 instead of SigLIP "unsuccessful". No numbers given.
- GEdit-Bench: perceptual quality 7.43 but instruction following (G_SC) 4.93, which they blame on thin editing data and the low-resolution SigLIP.

### OmniGen2

- Source: https://arxiv.org/abs/2506.18871 (PDF https://arxiv.org/pdf/2506.18871). Code: https://github.com/VectorSpaceLab/OmniGen2
- VLM: Qwen2.5-VL-3B. "During the majority of the training process, the VLM is frozen." The diffusion transformer (about 4B) is random-initialised, Lumina-Image-2.0 style.
- Layer: "the rich hidden states from the VLM's final layer", variable length, text-token states only. Code `_get_qwen2_prompt_embeds` uses `.hidden_states[-1]`.
- Connector: a lightweight two-layer transformer refiner (same block as Lumina-Image-2.0). It aligns VLM hidden states, VAE features and noisy latents before the main blocks.
- Why not MetaQuery: fixed query tokens "can create an information bottleneck". No ablation compares the two.
- Image tokens: not passed from the VLM. Reference images go as Flux-VAE latents. The paper says VAE already gives the visual detail.
- Spatial ablation: Omni-RoPE (positional encoding across images) is argued for localisation. The ablation table (Table 5) covers reinforcement-learning stages, not the VLM join. I found no ablation of the VLM side itself.

### Step1X-Edit

- Source: https://arxiv.org/abs/2504.17761 (PDF https://arxiv.org/pdf/2504.17761). Code: https://github.com/stepfun-ai/Step1X-Edit (`modules/conditioner.py`)
- VLM: Qwen2.5-VL-7B (class name `Qwen25VL_7b_Embedder`). The paper says "Qwen-VL".
- Layer: code reads `outputs['hidden_states'][-1]` and drops the first 217 tokens (the prefix). A commented line shows a layer-8 alternative; no result reported for it.
- Prompt order in code: prefix text, then image, then instruction. All image and instruction token embeddings after the prefix are kept (max 640).
- Connector: a "token refiner" (paper cites HunyuanVideo-style refiner), plus a mean-pooled embedding projected by a linear layer into a global vector. Size: unknown.
- Training: "we jointly optimize the connector and the downstream DiT using only the diffusion loss". It does not say the MLLM is frozen. Treat as likely frozen, unconfirmed.
- Image path: the reference image is VAE-encoded, linearly projected to tokens, and concatenated with noisy tokens along the sequence (OminiControl style). The paper says token concatenation beat channel concatenation (FLUX-Fill) and extra causal attention (SeedEdit) for the balance between instruction following and detail, but gives no ablation table.
- Spatial ablation: none found.

## 3. Patterns across systems

1. Frozen VLM is the norm. Only Bagel trains the language model; it is a joint model, not a join. MetaQuery Table 2 shows frozen costs about 0.02 GenEval versus tuning the VLM.
2. Final-layer hidden states are the default. Qwen-Image, OmniGen2, Step1X-Edit all take the last layer by code. MetaQuery, BLIP3-o and UniWorld do not state a layer. No paper I read ablates the layer index. Middle-layer conditioning is therefore untested here.
3. Two connector styles: variable-length hidden states with a light refiner (Qwen-Image, OmniGen2, Step1X-Edit) or fixed learnable queries with a deeper connector (MetaQuery, BLIP3-o). Only MetaQuery tests both; last-layer tokens and 64 queries tie on GenEval (0.55 vs 0.56), and 512 queries edge ahead on DPG (78.43 vs 78.41). The MetaQuery authors' own later comparison (Table 9, Qwen2.5-VL-3B) is about equal on image quality and alignment. Queries help on world-knowledge tests.
4. For editing, every system that cares about pixel consistency adds a separate pixel path (VAE latents, or SigLIP in UniWorld). VLM tokens alone gave poor reference consistency (UniWorld failed attempt; Qwen-Image-Edit sentence).
5. The VLM side helps instruction following and semantic reasoning, not layout precision. Best evidence: Bagel dropping ViT tokens (minimal GEdit change, 16% drop on Intelligent Edit); Qwen-Image-Edit's qualitative claim; UniWorld's high perceptual score with low instruction score.
6. Passing VLM image tokens is split: Qwen-Image-Edit, Step1X-Edit, UniWorld, Bagel pass them. MetaQuery passes only query outputs. OmniGen2 passes text-token states only.

## 4. What I did not find

- No paper isolates spatial or layout fidelity of the VLM join with a number. GenEval has a position sub-score, but none of these ablations report it separately.
- No ablation of the VLM layer index in any of them.
- Sizes unknown: BLIP3-o query count and layer; UniWorld MLP size and layer; Step1X-Edit refiner size and whether the MLLM is frozen.
- Qwen3-VL as the VLM: none of these systems uses it in the sources I read. Its DeepStack (multi-level visual features injected into the LLM layers) was not checked here. If we use Qwen3-VL, the last-layer choice should be re-checked against that.

## 5. Notes for this project (inference, not from the sources)

Our target is a binary change map, where position precision matters more than semantic richness. The sources suggest: take last-layer states from a frozen VLM, keep a separate pixel-level path for the frame (VAE, DINOv3 or SigLIP), and use the VLM mainly for the intent text and for semantic reading of the frame. A small refiner (OmniGen2 style, 2 layers) is the cheapest connector. A layer-index ablation (last layer against one or two middle layers) is a cheap experiment, since nobody has published it.
