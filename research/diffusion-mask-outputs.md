# Diffusion models that output masks or layouts (ticket #38, map #35)

Date: 2026-12-01. Status: research note, no code changed.

Question: is an image diffusion transformer a sensible way to output a binary Change Mask (224x400, a few small rectangles, some all-black No Change Windows), compared with outputting boxes or layout tokens?

Method: I read the primary papers (arXiv PDFs) and checked each claim against the text. Where a paper does not say something, I mark it **UNKNOWN**. Where I reason from the papers, I mark it **Inference**.

## 1. Short answer

- Diffusion for binary masks is well established. It works, but in the papers it is conditioned on a strong image signal and it is scored with IoU or Dice on large targets. Source: SegDiff, MedSegDiff, DDP (section 3).
- No paper I read tests a very sparse target (a few small rectangles, many empty masks). The "collapse to empty" failure is **not reported** in any source below. It is a plausible risk, not a documented one (section 4).
- The Change Mask is a union of at most 10 axis-aligned rectangles (GLOSSARY: Significant Region, Change Map). That is a box set, not a free-form mask. A box or layout route (DiffusionDet, LayoutDM style) matches the data structure better. A pixel route gives a simple loss and a simple "No Change" case. **Inference.**
- Pretrained image priors help when the image is the main signal and the model is fine-tuned (Marigold, Lotus, DDP, VPD). The cited gains are for depth and semantic segmentation, not for text-conditioned sparse masks. Transfer to this task is **UNKNOWN**.
- A cheap control is a deterministic one-step regressor with the same backbone. Two papers show it can match or beat the multi-step diffusion model (section 3.5).

## 2. Survey table

| Paper | Output | Parameterisation / loss | Metrics | Pretrained prior? |
|---|---|---|---|---|
| SegDiff (Amit et al.) https://arxiv.org/abs/2112.00390 | binary mask, 1 channel | noise (epsilon) prediction, L2 on epsilon (Eq. 15); image fed through a separate encoder, summed with mask encoding (Eq. 17); 100 steps | mIoU, F1, WCov, boundary F | No. Weights random for SegDiff (the text contrasts it with baselines that use pretrained weights) |
| MedSegDiff (Wu et al.) https://arxiv.org/abs/2211.00611 | binary mask, medical | diffusion on label x0; adds a Fourier-domain filter (FF-Parser) to remove noise in features | Dice, IoU | Not checked (**UNKNOWN**) |
| DDP (Ji et al.) https://arxiv.org/abs/2303.17559 | semantic mask, BEV map, depth | predicts the map (x0) from the noisy map; task loss (cross-entropy for segmentation, not L2); map encoded and scaled to [-scale, +scale]; DDIM with time difference td; "self-aligned denoising" in the last 5k iterations | mIoU (83.9 Cityscapes, 70.6 nuScenes BEV) | Yes. Image encoder is a pretrained ConvNeXt or Swin; map decoder is light |
| Analog Bits (Chen, Zhang, Hinton) https://arxiv.org/abs/2208.04202 | discrete data as real-valued bits | x0 prediction, L2; self-conditioning; asymmetric time intervals; bits shifted and scaled from {0,1} to {-b,b} | FID, captioning metrics | No |
| Pix2Seq-D, panoptic masks (Chen et al.) https://arxiv.org/abs/2210.06366 | panoptic mask as analog bits | x0 prediction with analog bits, softmax cross-entropy on logits (paper: "yields better performance" than L2), input scale b, per-pixel weight 1/c^p to help small instances | PQ | Yes. Image encoder from Pix2Seq Objects365 detection checkpoint; mask decoder pretrained on MS-COCO panoptic |
| DiffusionInst https://arxiv.org/abs/2212.02773 | instance masks from noisy boxes and filters | noisy boxes and filters denoised; dynamic mask head | AP | Not checked (**UNKNOWN**) |
| VPD (Zhao et al.) https://arxiv.org/abs/2303.02153 | features, not samples: uses a pretrained text-to-image diffusion model as a backbone | task heads on features and cross-attention maps | oIoU 73.3 on RefCOCO val (referring segmentation); mIoU; RMSE | Yes (Stable Diffusion) |
| Marigold (Ke et al.) https://arxiv.org/abs/2312.02145 | depth, as a 3-channel image in the SD VAE latent | fine-tunes Stable Diffusion v2 and keeps its v-objective; text off; image latent concatenated to input; test-time ensembling | AbsRel, delta1 | Yes. Fine-tuned from SD with only synthetic data |
| Lotus https://arxiv.org/abs/2409.18124 | depth, normals | x0 prediction instead of noise; single step at t = T; "detail preserver" | AbsRel etc. | Yes |
| Fine-tuning ... is easier than you think https://arxiv.org/abs/2409.11355 | depth, normals | shows a flaw in the DDIM inference of earlier depth models; fix gives deterministic single-step inference; then end-to-end fine-tuning with task loss | AbsRel etc. | Yes |
| DiffusionDet (Chen et al.) https://arxiv.org/abs/2211.09788 | boxes (set) | noisy boxes padded to N; "concatenating random boxes works best" for padding; ground-truth boxes are scaled (signal scaling) because SNR matters; set-prediction loss (matching) for class and box | AP | Backbone pretrained; diffusion head trained |
| LayoutDM (Inoue et al.) https://arxiv.org/abs/2303.08137 | layout tokens (category, quantised position and size) | discrete diffusion with a [MASK] state; constraints by masking or logit adjustment, no retraining | FID, Max IoU, alignment, overlap | No |
| LayoutDiffusion (Zhang et al.) https://arxiv.org/abs/2303.11589 | graphic layout tokens | discrete diffusion with a block-wise transition matrix for heterogeneous elements | FID, Max IoU, alignment, overlap (checked for LayoutDM; same family) | No |
| LayoutDiffusion (Zheng et al.) https://arxiv.org/abs/2303.17189 | layout to image (the other direction) | object-aware cross-attention | FID, CAS, DS | Yes (not our direction) |

Note: the two papers called "LayoutDiffusion" are different. Only Zhang et al. outputs a layout.

## 3. Findings

### 3.1 Parameterisation: epsilon, x0, or v

- SegDiff predicts epsilon (noise) with an L2 loss (Eq. 15 in the paper).
- Analog Bits predicts x0. The paper says: "for Bit Diffusion, predicting x0 is much more effective than predicting epsilon" (CIFAR-10 result with self-conditioning). That is about discrete data as bits, which is close to our case.
- Lotus argues noise prediction is "harmful for dense prediction" because of prediction variance at early denoising steps, and trains x0 prediction instead.
- DDP and Pix2Seq-D predict the clean map or bits and use cross-entropy, not L2.
- Marigold keeps the v-objective of Stable Diffusion v2.
- Takeaway: for dense, near-binary targets the newer work leans to x0 (or v) with a task loss. Epsilon prediction is the older choice. **Inference:** for our target, x0 plus a task loss (BCE or Dice mixed in) is the safer default.

### 3.2 Binary and bit encodings

- A binary mask is already one bit per pixel. Analog bits then reduces to: map {0,1} to {-b,+b}, add Gaussian noise, threshold at 0 at the end. Analog Bits states there is "no hard constraint" that the model outputs exact bits; the output is thresholded.
- Input scale b changes the signal-to-noise ratio at a given time step (Pix2Seq-D Fig. 3; DDP "scale"; DiffusionDet "signal scaling"). All three papers report that the scale matters. DiffusionDet says detection favours a higher signal scale than image generation.
- The project already uses [-1, 1] folded tokens for `change_map_pixels` (GLOSSARY). That is equal to analog bits with b = 1. The scale b was not (as far as the GLOSSARY shows) tuned. **UNKNOWN whether it was tried.**
- Self-conditioning (feed the previous x0 estimate back in) is reported as a large gain for bits (Analog Bits). Pix2Seq-D and DDP use similar ideas (asymmetric time, self-aligned denoising). Whether it helps a sparse mask is **UNKNOWN**.

### 3.3 Known failure modes for sparse binary targets

What the sources actually say:

- **Large objects dominate the loss.** Pix2Seq-D: with a pixel loss, "large objects will have more influence than small objects" and this "makes learning to segment small instances inefficient". Their fix is a per-pixel weight w = 1/c^p, where c is the size of the object the pixel belongs to. This is the closest primary evidence for our small-rectangle case.
- **Number of steps needed may depend on mask size.** SegDiff notes that Vaihingen (low mask ratio) needs more denoising steps to saturate than Cityscapes and MoNuSeg. The authors say this "requires further validation". So it is a hypothesis, not a result.
- **Variance from noise prediction.** Lotus (section 3.1).
- **Train/test mismatch.** DDP: at test time the model sees its own noisy predictions, not noised ground truth. Their "self-aligned denoising" fixes it and gives a gain.
- **Blur.** No source I read reports blur in binary mask outputs. Blur is more a point-estimate problem (MSE regression) than a diffusion one. **Not reported.**
- **Collapse to empty, class imbalance, No-Change handling.** **Not reported** in SegDiff, MedSegDiff, DDP, Pix2Seq-D, VPD or the layout papers. I searched the texts for "imbalance", "empty", "trivial", "degenerate" and found no relevant statement.

Inference (not from a source): when the image or text carries little signal about where the change is, the best x0 under L2 is the mean mask, which is near zero for sparse masks. The sampler then produces a near-empty mask. This matches the "caption arms collapse" observation in the task but has not been tested here. The Floors in the GLOSSARY (always predict No Change) are the right yardstick for it.

### 3.4 Metrics used

- Segmentation: mIoU, Dice, F1, boundary F, weighted coverage (SegDiff, MedSegDiff, DDP). Panoptic: PQ (Pix2Seq-D). Referring: oIoU (VPD).
- Detection: AP (DiffusionDet, DiffusionInst).
- Layout: FID, Max IoU, alignment, overlap (LayoutDM family). These score realism and structure of generated layouts, not agreement with one ground truth.
- None of these treats "ground truth empty" as a case. IoU is undefined or 0/0 for an empty mask and empty prediction. **Inference:** score No Change Windows separately (detect empty vs not, plus Spill from the GLOSSARY).
- Averaging many samples (SegDiff generated inferences; Marigold test-time ensembling) is used to get a stable point estimate. Marigold shows a gain from ensembling up to 20 predictions.

### 3.5 Did pretrained image priors help?

- Depth: yes. Marigold reaches state of the art zero-shot after fine-tuning Stable Diffusion on synthetic data only. Lotus and the "easier than you think" paper reach similar or better results with a single deterministic step, so the multi-step sampling was not the source of the gain; the prior plus fine-tuning was.
- Semantic segmentation and BEV: DDP uses pretrained ConvNeXt or Swin encoders. VPD uses Stable Diffusion features and reports referring segmentation (73.3 oIoU on RefCOCO val).
- Panoptic: Pix2Seq-D starts from pretrained detection and panoptic checkpoints.
- SegDiff trains from random weights and still beats pretrained baselines on its datasets, so a prior is not required for binary masks of large objects.
- **Not tested in any source:** a pretrained image generator fine-tuned to output a mask of GUI rectangles from a screen frame plus text. A screen-recording frame is far from natural-image data. **UNKNOWN.**

### 3.6 Boxes and layout tokens versus pixels

- DiffusionDet diffuses box coordinates. Key details: pad ground truth to a fixed count N with random boxes (best strategy), scale coordinates for a good SNR, use a set-matching loss. Empty images are handled because the classifier head can label every box as background. This gives a natural "No Change" output. **Inference** from the design; the paper reports AP, not empty-image behaviour.
- LayoutDM and LayoutDiffusion (Zhang) use discrete tokens with a [MASK] state. They are trained for unconditional or constrained generation of design layouts and scored by FID and Max IoU. A conditional version (screen frame plus Caption to boxes) would be new work. Their metrics do not directly measure agreement with one true box set.
- **Inference on fit:** the Change Mask has at most 10 rectangles. A set of 10 boxes with a "present" flag is a compact, exact encoding. It avoids blur, avoids ragged edges, and makes the No Change case a plain "all flags off". Cost: a set-matching loss and a different Target in the repo, and the box route loses nothing the metrics (Mask MSE, Spill, Region LPIPS) can see once boxes are drawn back to a mask.
- **Inference on risk for both routes:** if conditioning is weak, a stochastic generator may ignore it. The deterministic one-step baseline (section 3.5) is a cheap check.

## 4. What this means for the map (#35) and ticket #43

1. A DiT on the 28x50x64 token grid is a sensible but not obviously best route. Treat it as one arm. Add a deterministic one-step (or plain regression) baseline on the same backbone.
2. If the DiT arm is kept, try: x0 (or v) prediction; BCE or Dice added to the loss; tune input scale b; self-conditioning; small-object weighting like Pix2Seq-D's 1/c^p.
3. Add a box-set Target (up to 10 boxes plus presence flags, DiffusionDet-style) as the main alternative.
4. Score No Change Windows separately; keep the always-No-Change Floor as the bar.
5. Do not expect a pretrained image prior to help much on screen frames without a test. Mark as open.

## 5. Unknowns (honest list)

- No primary source reports collapse to empty or blur for sparse binary masks.
- No source tests text-plus-frame to mask of GUI regions.
- Effect of the input scale b and of self-conditioning on sparse masks.
- Whether a pretrained image generator helps on screen recordings.
- MedSegDiff and DiffusionInst: I read only abstract-level and method-summary text; parameterisation and priors not checked.
- Referring segmentation with a diffusion generator that outputs the mask (not a backbone): I found only VPD, which uses diffusion as a feature extractor.
- I did not run any experiment. Paper numbers are as reported by the authors.

## 6. Sources (all arXiv, primary)

- SegDiff https://arxiv.org/abs/2112.00390
- MedSegDiff https://arxiv.org/abs/2211.00611
- DDP https://arxiv.org/abs/2303.17559
- Analog Bits https://arxiv.org/abs/2208.04202
- Pix2Seq-D (panoptic) https://arxiv.org/abs/2210.06366
- DiffusionInst https://arxiv.org/abs/2212.02773
- VPD https://arxiv.org/abs/2303.02153
- Marigold https://arxiv.org/abs/2312.02145
- Lotus https://arxiv.org/abs/2409.18124
- Fine-tuning image-conditional diffusion models is easier than you think https://arxiv.org/abs/2409.11355
- DiffusionDet https://arxiv.org/abs/2211.09788
- LayoutDM https://arxiv.org/abs/2303.08137
- LayoutDiffusion (Zhang) https://arxiv.org/abs/2303.11589
- LayoutDiffusion (Zheng, layout to image) https://arxiv.org/abs/2303.17189
