# What did the DiT2VLM Previous-Target Hint arm show?

Ticket: diffusion-DDPM #49 (map #35). Sources are local and read-only: the DiT2VLM repo, its run folders and its memory notes. Nothing was run.

Names. The arm was first "Repeat-Last Hint" (code id `repeat_last`), then "Previous-Target Hint", then "Previous-Target CR Embedding". The baseline is the "Previous-Target Floor". Old file names are quoted as they are.

## Short answer

- **The trained Previous-Target Hint arm was never scored.** A model was trained with it, but nobody ran validation on it. No F1@3, AP or mIoU exists for it.
- The No Hint arm was scored once, late (6 Nov 2026): F1@3 0.014 on t10 validation. That is far below the Previous-Target Floor (0.154).
- The trained True Hint (Oracle) arm also did not beat the Floor. Its selection value was 0.038 on t10.
- So no hinted model ever beat the Previous-Target Floor in DiT2VLM at the "arms" tier. The hinted DINO model at tier_1k also ended below the Floor (0.190 against 0.209).
- The only number for the Previous-Target Hint is a rule, not a model: a fixed rule that reads the Previous-Target Hint map scores F1@3 0.101 to 0.112 on t10. That is below the Floor (0.154).

## 1. Was the arm run?

Yes, it trained. No, it was not scored.

| Item | Finding | Source |
|---|---|---|
| Spec | Ticket #5 builds the arm. Ticket #10 trains No hint, Wrong Hint and Repeat-Last Hint for N passes and asks for a t10 validation summary per arm. Both issues are still OPEN. No comments on either. | DiT2VLM issues #5, #10 |
| Hint content | The F7 to F8 regions (the previous Step Pair's Region Target), drawn as a Change Map on the 28 x 50 Token Grid, added to F8's visual tokens by a learned hint embedding. | #5; `GLOSSARY.md` |
| Training | Cluster job 127366 (AISurrey), commit `732bcfd`. 8 passes scheduled, 691 training Windows, DETR set head, LoRA on both towers, text input none, seed 35. `stopped_at_n: true` with N = 6. Checkpoint at pass 6 exists, with sha256. | `/mnt/hitchcock/scratch/oberon/dit2vlm_runs/aisurrey_ckpt_archive/runs/repeat_last_hint/result.json` |
| Scoring | None. `results/arms/report.md` scores only the No Hint arm (job 127364). The only file in `arms_val_127364/out/` is `no_hint.json`. `steps.jsonl` holds training loss only. | `/mnt/hitchcock/scratch/oberon/DiT2VLM/results/arms/report.md`; `/mnt/hitchcock/scratch/oberon/dit2vlm_runs/arms_val_127364/out/` |
| Gate | The planned gate (Hint Probe, BornCG) was never run. BornCG stays sealed. `hypothesis.md` lists "Repeat-Last Hint minus floor" as reported-only, not part of the gate. | `hypothesis.md` |

The Wrong Hint arm (job 127365) trained the same way. It was not scored either.

## 2. What exists: training loss

Mean training loss per pass (same seed and order on every arm). These are loss values, not scores, and not a validation result.

| Arm | Pass 1 | Pass 2 |
|---|---|---|
| True Hint (pilot) | 8.92 | 7.91 |
| No hint | 8.72 | 7.97 |
| Wrong Hint | 8.61 | 7.98 |
| Repeat-Last (Previous-Target) Hint | 8.76 | 8.05 |

The Previous-Target Hint arm's loss over all 8 passes: 8.76, 8.05, 7.72, 7.49, 7.32, 7.14, 6.92, 6.82 (`result.json`).

Source: `/mnt/hitchcock/scratch/oberon/DiT2VLM/results/pilot/passes1-3_hint_use.md`. The note says: "The True Hint brings no training advantage either." The four arms have almost the same loss. That is weak evidence that no arm read its hint. It is not a score.

## 3. What was scored on validation (t10, K = 3)

All numbers are validation (t10, 343 Windows, 232 with a target). No test split and no BornCG number exists for any arm.

### 3a. Trained arms (the only trained-model scores)

| Line | F1@3 [95% CI] | Hit@3 | No Change acc. | Source |
|---|---|---|---|---|
| Previous-Target Floor | 0.154 [0.114, 0.203] | 0.599 | 0.595 | `results/pilot/floor_t10.json`; `results/arms/report.md` |
| No Hint, pass 6 (N = 6) | 0.014 [0.004, 0.025] | 0.478 | 0.054 | `results/arms/report.md` |
| True Hint (Oracle pilot), its N | 0.038 (no CI; N was chosen on it, so it leans high) | n/a | n/a | `results/arms/report.md`; `n_record.json` |
| Previous-Target Hint, trained | not scored | | | |
| Wrong Hint, trained | not scored | | | |

Notes. The No Hint interval uses 200 bootstrap resamples, seed 35. The No Hint value was scored once, with no selection. The Floor also scores 0.155 [0.088, 0.232] on the 120-Window t10 subset used by the head-only test.

Pilot True Hint, t10 F1@3 by pass: 0.022, 0.026, 0.026 for passes 1 to 3. The Floor in the same note is 0.154. Source: `results/pilot/passes1-3_hint_use.md`. At pass 3 the answers sit about as close to the Region Target as to a random other Window's target (best IoU 0.045 against 0.036). So the model did not read the True Hint.

Head-only test on frozen features (`results/pilot/head_only/NOTE.md`): a fresh set head on the True Hint reaches F1@3 0.053 [0.026, 0.084] at best, against the no-hint head's 0.015 [0.000, 0.033] and the Floor's 0.155. The hint is almost linearly readable in the features (ROC AUC 0.981), but the readout fails to use it. This is for the True Hint, not the Previous-Target Hint.

### 3b. Rule-based readouts (no training)

`results/ceiling/report.md` reads the hint maps with a fixed rule. It is not a trained model. It shows what the hint map is worth.

| Line | F1@3 [95% CI] | Hit@3 | Source |
|---|---|---|---|
| True Hint, rule `half` | 0.783 [0.736, 0.830] | 0.983 | `results/ceiling/report.md` |
| True Hint, rule `any` | 0.549 [0.495, 0.604] | 1.000 | same |
| Previous-Target Hint, rule `any` | 0.101 [0.069, 0.140] | 0.603 | same |
| Previous-Target Hint, rule `half` | 0.112 [0.077, 0.151] | 0.591 | same |
| Wrong Hint, rule `any` | 0.006 [0.000, 0.018] | 0.190 | same |
| Previous-Target Floor (exact boxes) | 0.154 [0.114, 0.203] | 0.599 | same |

The Previous-Target Hint map, read by a rule, scores below the Floor. The rule snaps boxes to the 28 x 50 grid and loses some accuracy. So the map carries no more than the Floor already has, and a little less after grid snapping. A model given this map has nothing new to learn from it that the Floor does not already give.

### 3c. Later tier runs (True Hint, not Previous-Target)

Tower ablation spec #34 (DiT2VLM): DINO BCE tier_1k, True Hint, scored 0.190 against the Previous-Target Floor 0.209. That is also below the Floor. No tier run used the Previous-Target Hint.

## 4. Did the hinted model beat the Floor?

No. No hinted model in DiT2VLM beat the Previous-Target Floor on validation.

- Previous-Target Hint (trained): never scored, so no claim either way.
- True Hint (trained): below the Floor (pilot 0.038 against 0.154; tier_1k 0.190 against 0.209).
- No Hint: far below the Floor (0.014 against 0.154).

The reason is stated in the project notes: the Receiver failed to be a working model (a mostly input-independent layout), so a hint could not help. It is not shown that the hint lacks information. See `results/pilot/passes1-3_hint_use.md`: "a BornCG gate run from this pilot would fail for want of a working Receiver, not because the hint lacks information."

## 5. Caveats

- **Not scored** is not the same as **scored and failed**. Do not cite a Previous-Target Hint F1@3 from DiT2VLM. There is none.
- The arms used the DETR set head, the pilot recipe, N = 6 chosen on the Oracle arm, and 691 training Windows. The recipe was weak (the No Hint model scored 0.014). A weak base makes any hint comparison low in power.
- The No Hint and Oracle values differ in how N was picked. The Oracle's 0.038 leans high. The No Hint value is unselected.
- Names. The arm is called `repeat_last_hint` / `repeat_last` in code, run folders and checkpoints. Files say "Repeat-Last Floor" for the Previous-Target Floor. `hypothesis.md` still says "Repeat-Last" (pre-registered text; a naming note on 22 Oct 2026 covers it).
- The Floor is 0.154 on t10 (Significant Regions only, DETR-era scoring) and 0.209 on tier_1k validation. Do not mix the two.
- Metrics. Only F1@3 and Hit@3 were used here. No AP and no mIoU exist for these arms. Hit@3 is a coarse check, not the measure.
- Ticket status: #5 and #10 are open in the tracker, although the arm trained. The tracker did not record the result.

## 6. What this means for a residual design in a new diffusion experiment

A residual design gives the model the previous change map as an input.

- **DiT2VLM gives no evidence for or against it.** The trained Previous-Target Hint arm was never scored. The idea is not tested, so it is still open and not "already known to fail".
- **The map alone is weak.** Read by a rule, the previous change map scores 0.10 to 0.11 F1@3, below the Floor (0.154). The same rule on the true next map scores 0.55 to 0.78. So the previous map is an input that the Floor already uses. A residual model must add skill beyond copying it. Report any residual result against the Previous-Target Floor, and against a no-input model, in the same run.
- **Keep the floor in the comparison.** In DiT2VLM no model, with or without hint, reached the Floor. A new experiment should first show the base model passes the Floor with no hint. Otherwise a hint arm is not readable.
- **Make the comparison paired.** Use the same Windows, seed and N for the arms (No Hint, Previous-Target input, Wrong input, True input). The Wrong input arm is the control for "the model uses the input at all". The ceiling table shows it scores 0.006 by rule.
- **The idea is partly new.** DiT2VLM only injected the map into a VLM at F8's tokens through a hint embedding. A diffusion model that takes the previous map as conditioning, and predicts the next map or the change from it, is a different setting. The residual design is therefore new for the diffusion case, but the prior is low: the previous map alone is worth less than the Floor.
- **Cheap first step.** Score the Previous-Target Floor on the new split and metric, as the dependent ticket (#43) does. Then train the residual model and compare it with that Floor and with a model given no map.

## Sources read

- DiT2VLM issues #5, #10, #34, #55 (`gh issue view`, `/mnt/hitchcock/scratch/oberon/DiT2VLM`).
- `/mnt/hitchcock/scratch/oberon/DiT2VLM/hypothesis.md`, `GLOSSARY.md`, `docs/adr/0001-receiver-detr-set-head-change-map-on-f8.md`.
- `/mnt/hitchcock/scratch/oberon/DiT2VLM/results/arms/report.md`, `results/ceiling/report.md`, `results/pilot/passes1-3_hint_use.md`, `results/pilot/head_only/NOTE.md`.
- `/mnt/hitchcock/scratch/oberon/dit2vlm_runs/aisurrey_ckpt_archive/` (README, `runs/repeat_last_hint/result.json`), `arms_val_127364/` (score script, log, `out/no_hint.json`), `arm_placement.json`.
- Memory notes `previous-target-floor-name.md`, `cr-embedding-names.md`.
