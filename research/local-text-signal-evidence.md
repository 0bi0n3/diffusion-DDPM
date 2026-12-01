# Local evidence: does Caption text carry information on where the next change happens?

Ticket #40, map #35. Local sources only, read-only. Written 1 Dec 2026.
Terms follow `GLOSSARY.md` (Caption, Previous-Target Floor, All-Black Floor, Significant Region).

## Short answer

No study shows that Caption text helps place the next change. Four studies, two projects, and all four read the same way:

- Nothing that uses text beats the Previous-Target Floor ("the same place changes again"). Margins to the Floor are large and every CI excludes 0.
- The text-vs-no-text tests are weak or mixed. The best case is one token-space reading in #7 (H3), and it is contradicted by the pixel reading.
- Every text test is made easier by a leaky Caption (see Caveats). A null here is therefore a strong null on the leak side, but the text signal is also hard to separate from a "is there any change at all" signal.
- The box-count check exists. It was written on 23 Nov 2026. Details below. The 1 Dec handoff says the verdict may not be in yet. It is in.

## Summary table

"Floor" is the Previous-Target Floor. Region LPIPS: lower is better. Region Token Cosine and mIoU: higher is better. CIs are 95% paired bootstrap, 1,000 resamples, seed 35, all on the validation split. Test and BornCG were not used for the diffusion studies.

| Study | Text arms | Metric | Text arm vs Floor (margin, CI) | Text vs no-text (diff, CI) | Verdict on text |
|---|---|---|---|---|---|
| diffusion-DDPM #7 v1, Masked Frame, 100 val Windows (70 with change) | Caption-only vs Unconditional; Frame+Caption vs Frame-only is not a registered pair | Region LPIPS (lower is better) | Caption-only .536 vs Floor .371: +.165 [+.137, +.194] (worse) | H3 Caption-only minus Unconditional: -.001 [-.010, +.008] | Not supported on pixels |
| same | same | Region Token Cosine (higher is better) | Caption-only .566 vs Floor .711: -.145 [-.185, -.104] (worse) | H3: +.026 [+.014, +.038] | Supported on tokens. Pixel and token readings disagree. Recorded, not resolved |
| same | Frame+Caption (diverged) | Region LPIPS | .806 vs Floor .371: +.434 [+.396, +.473] | H2 Frame+Caption minus Caption-only: +.270 [+.239, +.302] (worse) | Training failure, not a test of text |
| diffusion-DDPM #21, two-frame, 604 val Step Pairs from 97 Windows | Frame+Caption only. No Caption-free arm | Region LPIPS (pixels) | .569 vs Floor .313: +.256 [+.243, +.269] (worse) | none possible | H1 refuted |
| same | same (Map Latent target) | Region Token Cosine | .583 vs Floor .713: -.131 [-.146, -.113] (worse) | none possible | H2 refuted |
| DiT2VLM #87, frozen Qwen3-VL-8B writes boxes, 56 conditions | Goal, Subgoal, Action and combinations vs None; own vs shuffled text | matched mIoU on Significant Regions | Best val .038 vs Floor .136 (ten-frame); best test .049 vs .106. Every one of 56 conditions below Floor, CI excludes 0 | T2 (G+S+A minus None, grounding): -.005 [-.018, +.005] ten-frame; -.006 [-.017, +.002] two-frame. T1 (own minus shuffled): +.007 [-.002, +.018] / +.009 [+.003, +.017] | T2 fails. T1 holds on two-frame only, tiny, and confounded by answer class |
| DiT2VLM #93, Thinking gate, 100 ten-frame Windows, 200 two-frame pairs | Thinking arm (reasoning over G+S+A, Oracle view) vs Instruct | matched mIoU | Ten-frame .056 vs Floor .136: -.080 [-.132, -.029]. Two-frame .054 vs .117: -.063 [-.102, -.027] | Thinking minus Instruct: +.021 [-.009, +.054] / +.037 [+.020, +.054] | Gate passes on two-frame only. Mostly box count (below). Forced-answer rate voids any null |

## Study details

### diffusion-DDPM #7: tier_1k Masked Frame (v1, the PREREG run)

Source: issue #7 and `results/tier_1k_masked_frame/v1/report.md` (also `PREREG.md`, `PREREG_ADDENDUM_v2.md`).

- Four Conditioning Arms (Unconditional, Caption-only, Frame-only, Frame+Caption), 20k steps, batch 64, seed 35, k = 8 samples, 50 Euler steps. 100 val Windows, 30 No Change, 70 with change. Two Windows have no previous pair.
- Region LPIPS on Windows with change (issue comment): Copy-F8 .126, Previous-Target .371, All-Black .445, Caption-only .536, Unconditional .537, Frame-only .565, Frame+Caption (diverged) .806.
- So Caption-only is worse than the All-Black Floor on Region LPIPS: +.091 [+.079, +.104]. On Region Token Cosine it is better than All-Black by +.018 [+.008, +.029] and worse than the Floor by -.145.
- H3 (Caption-only vs Unconditional) is the only direct text test:
  - Region LPIPS: -.001 [-.010, +.008]. Not supported.
  - Region Token Cosine: +.026 [+.014, +.038]. Supported.
  - Full-frame LPIPS: -.028 [-.039, -.016]; MSE: -.0025 [-.0033, -.0017]. These include the 30 No Change Windows. The table shows most of the gain sits there: Mask MSE on No Change Windows is .014 (Caption-only) against .045 (Unconditional). This is a reading of the table, not a registered test. It hints that Caption text helps with "is there a change", not with "where".
- Checkpoint caveat: Caption-only final validation loss was +47% over its minimum (step 5k), so it is flagged as overfitted. Frame-only was flagged at +15%. Unconditional was not flagged. The flag is recorded; the final EMA checkpoint was scored as the PREREG says.
- Frame+Caption diverged between steps 15k and 17k (loss 0.0105 to about 0.93). H1, H2, H4, H5 are compromised. v1 stays as the PREREG run.
- v2 (gradient clipping 1.0, all four arms, jobs 209024 to 209027, sample+score 209028): the addendum and guesses are committed. No v2 result is in any local source I read: the issue ends at "submitted", and the v2 branch holds only the addendum. v2 results are therefore not part of this view.
- PREREG guess for v2 H3 on pixels: 20%.

### diffusion-DDPM #21: two-frame tier_1k (Spec #14, PR #34)

Source: issue #21 and `results/two_frame_tier_1k/FINDINGS.md`, `report.md` on branch `spec-14-two-frame-changemap` (read with `git show`, no checkout).

- Only Frame+Caption was run, for two targets: Change Map (pixels) and Map Latent. 20k steps, gradient clipping 1.0, QK-norm on, k = 8. Gate runs (1k steps) passed.
- There is no Caption-free arm. The study therefore cannot say whether text helped. It can only say the best text-conditioned model is below the Floor.
- H1 (pixels vs Floor), Region LPIPS .569 vs .313: +.256 [+.243, +.269]. Refuted.
- H2 (Map Latent vs Floor), Region Token Cosine .583 vs .713: -.131 [-.146, -.113]. Refuted. Token MSE also worse (1.45 and 1.51 vs .87).
- Even best-of-8 (oracle choice of sample) stays below the single-sample Floor: Region LPIPS .502, Region Token Cosine .694 / .686.
- Against trivial floors: better than All-Black on Region Token Cosine (+.042 [+.032, +.053] pixels; +.033 [+.022, +.046] latent). Worse than All-Black on Region LPIPS (+.194 [+.186, +.201]). Better than Mean-Map on Region LPIPS (-.017 [-.028, -.007]). The authors read this as some location signal above static priors. The signal could come from the frame (Previous Frame) or from the Caption; the design cannot split them.
- The LPIPS flaw: continuous maps are fed to LPIPS without binarising; blank samples score about .39. This is labelled post-hoc and does not rescue H1 or H2, because the latent metrics refute independently. It does inflate the Region LPIPS gaps above.

### DiT2VLM #87: text probe (run as #92, PREREG #91)

Source: issue #87 comment; `results/text_probe/report.md` on branch `text-probe`.

- Frozen Qwen3-VL-8B-Instruct, no head, no training, writes boxes as text. Matched mIoU on Significant Regions. 56 conditions. Val: 100 ten-frame Windows, 200 two-frame pairs; test 99 and 200. Floors: val .136 / .117, test .106 / .086.
- Every condition is below the Floor and the CI of the gap excludes 0. The widest margin to 0 is the ten-frame Oracle view on test at -.056 [-.105, -.005].
- Seeing the next frame (Oracle view) does not rescue it (.05 to .10 below the Floor). The pipeline check reproduces the old zero-shot number (.038 vs .036).
- Preregistered verdicts, val, ten-frame / two-frame:
  - P1 wording (grounding minus current): +.001 [-.008, +.012] / -.011 [-.024, +.001]. Fails.
  - T1 content (own minus shuffled text): +.007 [-.002, +.018] / +.009 [+.003, +.017]. Fails on ten-frame; holds on two-frame (test +.008). Tiny, and confounded by answer class: shuffled text gives 27% no-box answers on ten-frame against 1%.
  - T2 any text (G+S+A minus None, grounding): -.005 [-.018, +.005] / -.006 [-.017, +.002]. Fails; reversed on two-frame test.
  - F1 (Predict minus Floor): -.121 / -.101. Refuted. O1 (Oracle minus Floor): -.101 / -.100. Refuted.
- Box-count confound inside #87: with the current wording an empty Text Input makes Qwen write no box (two-frame None: .003 mIoU, 91% no-box). So "any text helps" on two-frame with the current wording is a box-count effect. With the grounding wording the empty-text answers return boxes (.022) and the text effect goes away.
- Per-field and eight-Text-Input tables exist on val only (test has 8 conditions per input).
- Not stated in the report: whether the Captions used here are the same Gemma Captions written from all 10 frames. They come from the same tier_1k data, so the same leak very likely applies. I did not confirm it in a DiT2VLM source.

### DiT2VLM #93: Thinking gate (final report #96, PREREG #95)

Source: issue #93 comments; `results/thinking_gate/report.md` and `box_count_check/` in the `thinking-gate` worktree.

- Qwen3-VL-8B-Thinking, D2 Oracle view, Goal + Subgoal + Action, grounding wording, paired against #87's Instruct. 100 ten-frame Windows, 200 two-frame pairs, val.
- Ten-frame: Thinking .056, Instruct .035, gain +.021 [-.009, +.054]. Two-frame: .054 vs .017, gain +.037 [+.020, +.054]. The gate passes on two-frame only. The report says this is not a confirmed hypothesis.
- Thinking stays below the Floor: -.080 [-.132, -.029] ten-frame (Floor .136); -.063 [-.102, -.027] two-frame (Floor .117).
- Forced-answer rate: thinking hit the 4,096-token cap and the answer was forced on 87% of ten-frame rows and 73% of two-frame rows. The PREREG limit is 50%. So no null on either input counts as a refutation. Forced two-frame boxes are close to random in a 6-row smoke test (best IoU about .001; n = 6, motivating only).
- Thinking and Instruct are different checkpoints, so a gain is not tied to reasoning alone.
- Rows where thinking ended by itself (post-hoc, selected): +.103 [+.023, +.200] on 13 ten-frame rows; +.048 [-.017, +.104] on 54 two-frame rows.
- Two-frame traces loop ("Wait, ..."). No placement hint survives: Thinking's first box (.038) is below Instruct's first box (.047) on two-frame.
- Decision, 23 Nov 2026: the user stopped the Thinking arm at D2. D1, D3 and the Predict view will not run.

## The box-count check: the verdict exists

Does a verdict exist? Yes. It was computed on 23 Nov 2026 (Stage A at 08:54, full rows at 11:42 UTC).

Files (local, in the `thinking-gate` worktree; also on `origin/thinking-gate`):
`/mnt/hitchcock/scratch/oberon/dit2vlm_runs/frame10_heads/thinking_gate/wt/results/thinking_gate/box_count_check/report.md` and `.../full_rows/report.md` (with `rescore.json` beside each). Script: `scripts/thinking_gate_box_count_check.py`. The 1 Dec handoff asks whether the verdict "has come in"; this is it.

Rule, fixed before computing: if Instruct, capped per row at Thinking's box count (first k in answer order), brings the two-frame gain's CI to include 0 and its point estimate below +.01, then the gain is a box-count effect. Otherwise "placement plays a part".

| Rows | Instruct boxes per answer | Uncapped gain (two-frame) | Capped gain (two-frame) | Capped gain (ten-frame) |
|---|---|---|---|---|
| Stage A (100 two-frame pairs, 50 ten-frame Windows) | 4.30 | +.029 [+.004, +.051] | -.003 [-.028, +.020] | -.004 [-.053, +.040] |
| Full rows (200 pairs, 100 Windows) | 4.71 | +.037 [+.020, +.055] | +.010 [-.008, +.032] | +.003 [-.027, +.033] |

- Stage A: clear box-count effect by the rule (-.003, CI includes 0).
- Full rows: the CI includes 0, but the point estimate is +.0104, just over the +.01 cutoff. The rule's literal output is "placement plays a part". The report prints this line. The authors read it as mostly box count: the CI includes 0 and the gain falls from +.037 to +.010. I agree with that reading, and I note the literal rule output and the reading differ. With NMS 0.5 the capped gain is +.010 [-.009, +.032].
- Variants (first 1, 2, 3 boxes; k largest) give +.006 to +.012 on two-frame, all with CIs that include 0. "Thinking, first 1" minus "Thinking" is +.016 [+.004, +.031]: more boxes help Thinking itself a little.
- Even capped, Instruct and Thinking both sit below the Floor by -.06 to -.08 (CIs exclude 0).
- Reading for the text question: any Thinking gain over Instruct is mostly about how many boxes are written, not about where. No evidence that reasoning over the Caption improves placement.

## Caveats

1. Leaky Captions. Gemma wrote each Window Caption while looking at all 10 frames (F0 to F9). The Caption can describe the change the model must draw (stated in `report.md` of #7 and `FINDINGS.md` of #21). This makes text look better than a Caption written before the fact. Because text still fails to beat the Floor, the leak does not change the "no" answer, but a clean leak-free Caption has not been tested anywhere in this evidence. In #21 the same Window Caption is used for every Step Pair of the Window, so it can describe a neighbouring pair.
2. No clean text ablation in #21. Only Frame+Caption was run.
3. #7 v1 has a diverged Frame+Caption arm, and overfit flags on Caption-only (+47%) and Frame-only (+15%). v2 results are not available locally.
4. Pixel and token readings of H3 disagree in #7. Not resolved.
5. Metrics differ by study. Diffusion studies use Region LPIPS and Region Token Cosine on generated maps. DiT2VLM uses matched mIoU on text boxes. The `report.md` of #7 says the scores are not comparable with each other. Only the sign and size of each gap to its own Previous-Target Floor can be compared.
6. LPIPS on binary or masked maps is a weak metric (trained on natural images). The #21 binarisation flaw inflates Region LPIPS gaps.
7. Forced-answer rate: 87% / 73% in #93 means a null for Thinking cannot count as a refutation. It also means most Thinking answers are budget-forced.
8. Box-count confound: present in #87 (empty text gives no boxes with the current wording) and in #93 (see above). A text effect on mIoU can be a box-count effect.
9. Sample sizes are small: 100 Windows (70 with change) in #7; 100 and 200 rows in DiT2VLM. #21 has 604 pairs but from only 97 Windows, so the bootstrap is by Window.
10. All results are validation. #87 also has test, which agrees in direction.

## Sources read (all local, read-only)

- diffusion-DDPM issues #21, #7 (`gh issue view --comments`); `results/tier_1k_masked_frame/{PREREG.md,PREREG_ADDENDUM_v2.md,v1/report.md}`; on branch `spec-14-two-frame-changemap` (via `git show`): `results/two_frame_tier_1k/{FINDINGS.md,report.md}`.
- DiT2VLM issues #87, #93; `results/text_probe/report.md` (branch `text-probe`); `results/thinking_gate/{report.md,box_count_check/report.md,box_count_check/full_rows/report.md}` in the `thinking-gate` worktree.
- `/tmp/handoff-changemap-2026-11-22.md`, `/tmp/handoff-changemap-2026-12-01.md`, `/tmp/handoff_dit2vlm_2026-11-23*.md`.
