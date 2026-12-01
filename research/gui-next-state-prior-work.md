# Prior work on GUI and game-engine next-state prediction

Ticket: #37 (map #35). Date of survey: 2026-12-01.

## Question

What has prior work done to predict the next state of a GUI, a professional
software interface or a game screen? For each paper: the target, the
conditioning, the backbone, the dataset, and above all whether text or intent
measurably improved **where** the change happens, against a copy-previous or
no-text baseline.

## Method and limits

- Sources are the papers themselves (arXiv abstract and HTML pages) and
  official project pages. Every claim has a link.
- Some HTML pages were longer than the reader could take in one call (about
  100k characters read of 102k to 149k). Appendix text past that point was not
  read. Where a fact could sit there, it is marked "not found in text read".
- "Unknown" means: not found in the parts read. It does not mean the paper
  lacks it.
- The Oasis, Genie 3, and WHAM sources are blog or project pages. No peer
  reviewed text was read for them.
- arXiv IDs 2602.x, 2605.x, 2610.x are 2026 papers. They are recent and I
  found no independent replication or review for them.

## Main finding (short)

1. **No paper I read measures whether text or intent improves WHERE the change
   happens.** Their metrics are whole-screen (PSNR, LPIPS, FID, DINO,
   LLM-judge) or downstream agent success. None scores a changed-region mask.
2. **No paper I read reports a copy-previous baseline.** CUWM removed the
   unchanged pairs from its test set, so a copy baseline would not be tested
   on them.
3. **The "copy the input" failure is known and named.** Latent World Action
   Model (LWAM) calls it the "identity shortcut". This is the same problem as
   our Previous-Target Floor, in a different task.
4. **The only strong "where" signal in the literature is spatial, not
   textual.** NeuralOS gets cursor error from 130 px down to 1.6 px by adding a
   cursor-position map as input. That is a coordinate, not a sentence.
5. **Text helps a different thing: what the change looks like, and how well an
   agent can use it.** It does not have a measured effect on where.

## Comparison table

| Work | Target | Conditioning | Backbone | Data | Text/intent effect on WHERE change happens | Copy-previous baseline |
|---|---|---|---|---|---|---|
| ViMo | Next app screenshot (graphics, then text) | Current screen, action as natural-language instruction | Fine-tuned Stable Diffusion (graphics) + GPT-4o (text) | AndroidControl + AITW, 3,550 episodes | Not measured. Indirect: instruction vs command gives agent step accuracy 48.88 vs 46.01 (M3A) | None |
| NeuralOS | Next frame of Ubuntu desktop | Cursor position map, clicks, keys, previous frame; no text | RNN (2.2B) + diffusion UNet (263M) | ~2K agent + ~120K random demos | Not text. Cursor map cuts cursor error from dx 130.0 to 1.6 px | None found |
| CUWM | Next Office screenshot | Screenshot + action; text description of change as middle step | Qwen2.5-VL-7B (text) + Qwen-Image-Edit (render) | GUI-360, 339 test samples | Not measured (whole-screen metrics only) | None; unchanged pairs removed |
| Code2World | Next Android screen as HTML | Screenshot, action, goal | Qwen3-VL-8B | AndroidCode 80K pairs | Not measured | None |
| gWorld | Next mobile screen as code | Screen + action | 8B and 32B VLMs | Synthesised code data | Unknown (abstract only) | Unknown |
| LWAM | Latent of next screen | Screenshot, goal, last 6 actions, candidates | Qwen3-VL-8B + LoRA | 14,276 samples | Not measured; names identity shortcut | Not a baseline, but shortcut measured |
| LGWM / RSWT | Latent of next screen, for verification | Action | Unknown | ~1.85M transitions | Not measured | Unknown |
| GameNGen | Next DOOM frame | 64 past frames, 64 past actions; text removed | Stable Diffusion 1.4 | 70M examples from RL agent | No text | None |
| Genie | Next frame of 2D games | Latent actions learned without labels; image prompt | ST-transformer, ~11B | ~30k hours platformer video | No text in training | None |
| Matrix-Game | Next Minecraft video chunk | Reference image, 5 past frames, keys, mouse; no text | MMDiT 17B | ~2,700 h unlabeled + ~1,000 h labeled | No text | None |
| Oasis | Next Minecraft frame | Keys, mouse | Unknown (see repo) | Minecraft video | No text | Unknown |
| DIAMOND | Next Atari/CS:GO frame | Past frames, actions | Diffusion world model | Atari 100k | No text | Unknown |

## Per-paper notes

### GUI world models

**ViMo** (Luo et al., ICLR 2026). Source: <https://arxiv.org/abs/2504.13936>,
HTML <https://arxiv.org/html/2504.13936v2>.
- Target: next app screenshot, split into a graphic layer and a text layer.
  Text is replaced by symbolic placeholders ("Symbolic Text Representation",
  STR). A diffusion model predicts the STR graphics. An LLM (GPT-4o by default)
  fills in the text.
- Conditioning: current screen STR plus the action written as a natural
  language instruction (not a command).
- Backbone: fine-tuned pre-trained Stable Diffusion with extra input channels
  for the image (InstructPix2Pix style).
- Data: custom set from Android Control and AITW, 19 apps, 3,550 episodes,
  23,620 images. Split 2,853 / 349 / 348 episodes.
- Text/intent effect: the paper has an ablation (Table 6) on agent step
  accuracy. Neither static text nor instructions: 46.01 (M3A) / 43.13 (T3A).
  Instructions only: 48.88 / 47.28. Both: 50.16 / 49.20. The instruction vs
  command comparison is only qualitative (Fig. 4): command-conditioned models
  "failed to predict STR that aligns with the user's intent". This is about
  intent alignment and agent accuracy. It does not score where the change
  happens.
- Copy-previous baseline: none. The paper has no changed-region metric.
  Baselines are HTML-vision, IP2P*, UI-diffuser (Table 1: ViMo DINO
  consistency 0.74, IP2P* 0.74, HTML-vision 0.70, UI-diffuser 0.60).
- Caveat: the paper's Table 7 and Table 6 give different no-world-model T3A
  baselines (39.94 vs 43.13) and the reader could not explain it. Treat
  absolute numbers with care.

**UI-Diffuser** (Wei et al., 2023). Source: <https://arxiv.org/abs/2306.06233>.
Generates a mobile UI image from a layout and a text description (Stable
Diffusion). It is screen generation, not next-state prediction. It is a
baseline inside ViMo. The paper calls itself preliminary. No evaluation of
change location.

**NeuralOS** (Rivard, Sun, Guo, Chen, Deng; ICLR 2026). Source:
<https://arxiv.org/abs/2507.08800>, HTML <https://arxiv.org/html/2507.08800v2>.
- Target: next frame of an Ubuntu XFCE desktop at 512x384, as a 16-channel
  64x48 latent.
- Conditioning: cursor position (discrete embedding plus a Gaussian cursor
  map), left/right click, a keyboard press/release vector, and the previous
  latent frame by attention. No text conditioning. The paper says
  fine-grained keyboard input is not reliably modelled.
- Backbone: two-level LSTM (4,096 hidden, 2.2B parameters) plus a 263M
  diffusion UNet renderer.
- Data: about 2K agent demos and about 120K random-exploration demos, 30 s at
  15 fps each. Hard transitions (mean pixel difference above 0.1) are about
  2.8% of the data.
- Where change happens: the strongest evidence in this survey. Without the
  cursor map, cursor error is dx 130.0 / dy 95.8 px (random: 175.4 / 126.9).
  With it, 1.6 / 1.4 px. This is a spatial coordinate input, not intent text.
  On 73 clustered state-transition types, accuracy is 37.7% vs 1.4% majority
  vote.
- Copy-previous baseline: not found in text read. The data note that most
  frames change little, so such a baseline would be strong.
- Relevance for us: the model gets "where" from a coordinate. Our intent text
  has no coordinate.

**CUWM, Computer-Using World Model** (2026). Source:
<https://arxiv.org/abs/2602.17365>, HTML <https://arxiv.org/html/2602.17365v1>.
- Target: next screenshot in Word, Excel, PowerPoint.
- Conditioning: screenshot plus candidate action. Stage 1 (Qwen2.5-VL-7B)
  writes a text description of the change. Stage 2 (Qwen-Image-Edit-2509)
  renders the next screenshot from the screenshot and that text.
- Data: GUI-360, successful trajectories, pairs with unchanged pre/post frames
  removed. Train 2,876, validation 98, test 339.
- Text effect: Action-Only + Edit vs Base-Text + Edit: PSNR 11.09 to 12.45,
  LPIPS 0.48 to 0.39, FID 136.14 to 32.21. So text of the change helps whole
  screen quality a lot. Adding text to image input for the downstream agent
  mostly hurt (authors suggest cross-modal conflict).
- Where: not measured. No changed-region metric. The paper claims unchanged
  regions are preserved but does not quantify it.
- Copy-previous baseline: none. Unchanged pairs were filtered out, so the easy
  case is removed from the test set.
- Caveat: the ground-truth descriptions and the judge are both GPT-5. The
  results table 5 header was garbled in the read, so agent numbers were
  mapped from row lengths.

**Code2World** (2026). Source: <https://arxiv.org/abs/2602.09856>, HTML
<https://arxiv.org/html/2602.09856v1>.
- Target: next Android screen as renderable HTML.
- Conditioning: screenshot, action cue drawn on the image (circle for tap,
  arrow for swipe), task goal.
- Backbone: Qwen3-VL-8B, SFT then render-aware GRPO.
- Data: AndroidCode, over 80K pairs from AndroidControl; GUI Odyssey for
  out-of-distribution.
- Text/where: no ablation of the goal text; ablations are on training stages
  and rewards. No changed-region metric. Copy-previous: none (one qualitative
  note that a base model "merely reproduc[es] the initial state").
- Note: the action cue is drawn as a mark at a screen position, so it also
  carries a coordinate.

**gWorld / Generative Visual Code Mobile World Models** (2026). Source:
<https://arxiv.org/abs/2602.01576>. Next mobile GUI state as renderable web
code, 8B and 32B. Only the abstract was read. Conditioning, data size and
baselines: unknown. Where-change and copy-previous: unknown.

**How Mobile World Model Guides GUI Agents?** (2026). Source:
<https://arxiv.org/abs/2605.10347>. Compares four output formats (delta
text, full text, diffusion image, renderable code). Only the abstract was
read. Abstract says renderable code is best in-distribution and text feedback
is more robust out of distribution. No where-change result seen.

**Latent World Action Model (LWAM)** (Yu et al., 2026). Source:
<https://arxiv.org/abs/2610.14228>, HTML
<https://arxiv.org/html/2610.14228v1>.
- Target: a latent of the next screenshot (frozen Qwen3-VL-8B, mean-pooled).
- Conditioning: screenshot, goal, last six actions, K=3 candidate actions.
- Backbone: Qwen3-VL-8B + LoRA, 43.6M trainable parameters.
- Data: 14,276 training samples; AndroidControl, AITZ, GUI-Odyssey,
  AndroidWorld.
- Identity shortcut: the predicted future "mostly copies the current one".
  Measured as mean absolute pixel difference on 64x64 grayscale. A prediction
  is a shortcut when the true change is bigger and the predicted change is
  under 0.08. Severity grows with transition size for pixel-space models. The
  numbers sit in Figure 4 and were not readable.
- Fix: an action-aware contrastive loss with the current-state latent as a
  negative. AndroidWorld success: base agent 27.68, plus action head 36.36,
  plus transition head 38.18, plus contrastive 40.18.
- Where: no spatial measure. The shortcut analysis is global.
- Relevance for us: closest named match to our Previous-Target Floor. The fix
  (use the current state as a negative) is a candidate idea, not tested on
  masks.

**Right Screen, Wrong Transition (LGWM, RSWT-Bench)** (2026). Source:
<https://arxiv.org/abs/2610.11942>. Action-conditioned latent world model for
checking transitions, about 1.85M real GUI transitions, 0.987 AUC at 17 ms.
Only the abstract was read. Not a where-change study. Backbone and conditioning
detail: unknown.

### Game world models

**GameNGen** (Valevski et al., 2024). Source:
<https://arxiv.org/abs/2408.14837>, HTML <https://arxiv.org/html/2408.14837v2>.
- Target: next DOOM frame, autoregressive.
- Conditioning: 64 past frames (channel concatenation) and 64 past actions
  (learned token embeddings that replace text cross-attention). Text
  conditioning removed. Noise augmentation on context frames.
- Backbone: Stable Diffusion v1.4, all UNet weights trained.
- Data: 70M examples from a PPO agent playing ViZDoom (50M env steps).
- Results: single-frame PSNR 29.43, LPIPS 0.249. Humans pick the real game
  58% to 60% on short clips.
- Ablation: context length 1 frame PSNR 20.94, 2 frames 22.03, 8 frames 22.26,
  64 frames 22.36. Most gain comes from the first one or two frames. No
  action-conditioning ablation. No copy-previous baseline.

**Genie** (Bruce et al., 2024). Source: <https://arxiv.org/abs/2402.15391>,
HTML <https://arxiv.org/html/2402.15391>. Trained on video only, no text or
action labels. Latent actions (8 codes) learned from video. The abstract says
the model can be prompted with text, but text enters only as prompt images
(made with Imagen 2). Controllability: delta-t PSNR (t=4) 1.91 for platformers
with the final latent action model. No copy-previous baseline. About 30k hours
platformer data, ~11B parameters.

**Genie 3** (DeepMind, 2025). Described by DeepMind as text-promptable with
"promptable world events". I did not read a primary technical source in this
survey, so I make no claim about its text effect. Unknown.

**Matrix-Game** (Skywork, 2025). Source: <https://arxiv.org/abs/2506.18701>,
HTML <https://arxiv.org/html/2506.18701v1>. Image-to-world, MMDiT 17B,
initialised from HunyuanVideo I2V. Conditioning: one reference image, last 5
frames, keyboard (cross-attention) and mouse (MLP). It states it does not use
text. Compared only against Oasis and MineWorld. Keyboard accuracy 0.95 vs
0.77 (Oasis), mouse accuracy 0.95 vs 0.56. No action ablation, no copy-previous
baseline. Matrix-Game 2.0: <https://arxiv.org/abs/2508.13009> (not read).

**Oasis** (Decart and Etched, 2024). Sources: project page
<https://oasis-model.github.io>, repo <https://github.com/etched-ai/open-oasis>.
Minecraft frames from keyboard and mouse, real time. No formal technical
report found. Backbone and data details: unknown here. Press coverage only
beyond that, which I do not cite as evidence.

**DIAMOND** (Alonso et al., 2024). Source: <https://arxiv.org/abs/2405.12399>.
Diffusion world model used to train an RL agent on Atari 100k (mean human
normalised score 1.46). Only the abstract was read. Conditioning and baselines
unknown here.

**WHAM / Muse** (Microsoft Research, Nature 2025). Source:
<https://www.microsoft.com/en-us/research/project/wham/>. Bleeding Edge, over
1 billion image-action pairs. Conditioning is image and controller actions.
Not read beyond the project page. Text effect: unknown.

### UI change or region prediction

I searched for work that predicts the changed region of a screen from a
recording (query "predict where screen changes next GUI region prediction").
I found none. Closest related items, none read in full:
- ScreenLLM (<https://arxiv.org/html/2503.20978v1>): summarises screen
  recordings. Its text notes different actions cause different UI change
  sizes (zoom changes many pixels, typing few). It does not predict change.
- MONDAY (<https://arxiv.org/pdf/2505.12632>): works backwards from observed
  change to the action, using screen zones. Not a forecast.
- Gaze and render-rate patents: attention prediction, not pixel change.
So a changed-region mask target looks unstudied in what I found. A narrow
search can miss work, so say "not found" and not "does not exist".

## What this means for the map

- **Gap:** no prior result shows text steering where a change lands, and none
  gives a copy-previous floor to compare with. Our finding (text does not
  beat the Previous-Target Floor) is neither contradicted nor supported by
  published work. It is unmeasured there.
- **Likely reason:** in these papers the action carries the position (tap at
  x,y, cursor map, drawn arrow). Intent text names a goal, not a place. NeuralOS
  shows a coordinate input fixes position error strongly. This is an
  inference from the papers, not a tested claim.
- **Related risk:** with most frames unchanged or similar (NeuralOS: 2.8%
  hard transitions; LWAM: identity shortcut), a model can score well by
  copying. Report a copy floor next to every result.
- **Ideas to test later (not tested here):** (a) give a spatial hint (cursor
  or click position if the video has it) as an extra arm; (b) LWAM-style
  negative (the previous target as a negative); (c) report a shortcut
  severity split by change size, like LWAM.

## Sources

- ViMo: <https://arxiv.org/abs/2504.13936>
- UI-Diffuser: <https://arxiv.org/abs/2306.06233>
- NeuralOS: <https://arxiv.org/abs/2507.08800>
- CUWM: <https://arxiv.org/abs/2602.17365>
- Code2World: <https://arxiv.org/abs/2602.09856>
- gWorld: <https://arxiv.org/abs/2602.01576>
- Mobile world model study: <https://arxiv.org/abs/2605.10347>
- LGWM / RSWT-Bench: <https://arxiv.org/abs/2610.11942>
- LWAM: <https://arxiv.org/abs/2610.14228>
- GameNGen: <https://arxiv.org/abs/2408.14837>
- Genie: <https://arxiv.org/abs/2402.15391>
- Matrix-Game: <https://arxiv.org/abs/2506.18701>
- Matrix-Game 2.0: <https://arxiv.org/abs/2508.13009>
- Oasis: <https://oasis-model.github.io>, <https://github.com/etched-ai/open-oasis>
- DIAMOND: <https://arxiv.org/abs/2405.12399>
- WHAM: <https://www.microsoft.com/en-us/research/project/wham/>
- ScreenLLM: <https://arxiv.org/html/2503.20978v1>
- MONDAY: <https://arxiv.org/pdf/2505.12632>
