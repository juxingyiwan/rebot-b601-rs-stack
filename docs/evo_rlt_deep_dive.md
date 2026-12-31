[← Back to Repository Root](../README.md) · [Package README](../vla+rl/B601_RS_over_Evo-RLT/README.md) · [ScrewBulb Contact Mechanics](evo_rlt_screw_bulb_mechanics.md)

# Evo-RLT × ReBot B601-RS: Iterative Offline-to-Online HIL-RL Deep Dive

Built on [`MINT-SJTU/Evo-RLT`](https://github.com/MINT-SJTU/Evo-RLT) (`main` @ `43ae17a`), this track adapts **RL-Token + Chunk Actor-Critic** post-training to the encoder-zeroed **Seeed ReBot B601-RS** (dual-CAN follower `can0` + isomorphic RS leader `can1` for human-in-the-loop corrective collection), covering two tasks:

1. **`Cube2Box`** (historical task alias for `"Grasp the cube to the bowl"`): end-to-end 6-stage **Iterative Offline-to-Online HIL-RL** pipeline (`pi0.5` SFT → RL-Token → Transition Cache → Offline Chunk AC → Dual-CAN HIL Collection → Clean-Baseline Mixed AC Re-training). Post-retrain **`0%`-HIL autonomous evaluation** improved from **`3/10` (`r01`)** to **`7/10` (`r02`, `n=10`)** under Exp Group 2. *(Note: the `17,044`-frame `Cube2Box` SFT dataset and the `19,075`-frame `Cosmos Policy` `bowl` dataset are separate `50`-episode recordings.)*
2. **`ScrewBulb`** (`"Unscrew the light bulb"`): long-horizon multi-turn rotation using **`Wall-OSS-0.5` (`step 005892`)** with **chunk-anchor relative arm actions + absolute gripper** and unconditional lazy inference tokenization (`rtc=false`). After `10` HIL corrective episodes and offline iterative re-training, **`0%`-HIL autonomous evaluation** reached **`10/10` (`r01`, `n=10` pilot; no HIL-DAgger baseline)** vs **`8/10`** (`Wall-OSS-0.5` SFT). See [evo_rlt_screw_bulb_mechanics.md](evo_rlt_screw_bulb_mechanics.md) for contact-safety diagnostic analysis.

---

## 1. Algorithm & Reward Formulation

- **No in-loop weight updates**: `rebot_plan.py` enforces **`model_updates_during_recording=False`**. Every round strictly separates **(a) dual-CAN HIL corrective collection** from **(b) offline iterative re-training** and **(c) `0%`-HIL fully autonomous evaluation**.
- **Pure offline Stage 4 baseline**: Stage 4 trains the Chunk Actor-Critic (`beta=0.3`, `256×2`, `50,000` steps) strictly on offline cached transitions before any real-robot HIL round begins.
- **Sparse terminal reward**: Current `Cube2Box` and `ScrewBulb` pipelines assign **binary `0/1` terminal episode reward** (`episode_success` label) — shaped contact-torque rewards are not yet implemented, and `state.torq` is not stored in replay buffers.
- **Chunking & RTC reference**: Real-Time Chunking (RTC / Flow RTC) follows *Black et al. (2025), "Real-Time Execution of Action Chunking Flow Policies"*. `Cube2Box` (`pi0.5`) runs with **`rtc=true`**, whereas `ScrewBulb` (`Wall-OSS-0.5`) intentionally runs with **`rtc=false`** (see Section 5).

---

## 2. Six-Stage Pipeline (`Cube2Box`)

```text
[Multi-GPU Cluster]  Stage 1: pi0.5 SFT (50 demos, 17,044 frames, 1,600 steps)
                             │
                             ▼ (one-time checkpoint sync)
[Single RTX 3090]    Stage 2: RL-Token Encoder (60,000 steps, num_rl_tokens=1)
                             │
                             ▼
                     Stage 3: Offline Transition Cache (45 train eps / 7,420 chunks; 5 val eps / 890 chunks)
                             │
                             ▼
                     Stage 4: Pure Offline Chunk AC Baseline (beta=0.3, 256×2, 50,000 steps)
                             │
                             ▼
                     Stage 5: Dual-CAN HIL Collection (Online Replay, rtc=true, defer_encoding=true)
                             │
                             ▼
                     Stage 6: Clean-Baseline 50:50 Mixed AC Re-training (10,000 steps/round)
                              → followed by 0%-HIL fully autonomous evaluation
```

### RL-Token Encoder Training & In-Training-Set Diagnostics

> **Split caveat**: `evaluate_rl_token.py` reports **`"Fixed stratified diagnostic samples from training-source data; no independent encoder holdout."`** The plots below serve as convergence and representation-collapse diagnostics, not held-out generalization scores.

| Training Progression | In-Training-Set Diagnostic | Encoder Loss (30k vs 60k) |
| :---: | :---: | :---: |
| ![RL-Token training](../assets/evo_rlt/cube2box_rl_token_training.png) | ![RL-Token evaluation](../assets/evo_rlt/cube2box_rl_token_evaluation.png) | ![RL-Token 30k vs 60k loss](../assets/evo_rlt/cube2box_rlt_encoder_30k_60k_loss.png) |

---

## 3. Exp Group 1 Post-Mortem: Hyperparameters, Sawtooth Jitter & Policy Drift

Before locking the Exp Group 2 recipe, we ran a controlled ablation across `R1` (`412` chunks) and `R2` (`363` chunks) to diagnose why naive iterative fine-tuning fails on a physical robot.

### 3.1 Full Parameter Evolution (`G1-0` – `G1-7`)

| ID / Checkpoint | Configuration | Offline Val & Ref Deviation | Critic Gap / Drift | Real-Robot Behavior |
| --- | --- | --- | --- | --- |
| **G1-0 (`BASE`)** `step050000` | `beta=0.30`, 50K offline (`7,420` chunks) | `val_exec_mse=0.00538`, `val_ref_mse=0.00522` (`0.3654` sum) | `L2=0.000`, `r1` gap `+0.0219`, `r2` gap `+0.0455` | `r1` collection: `4/10` (40%), zero-HIL `0/10`, HIL `48.6%`, `rot>60°` `0/5` |
| **G1-1 (Naive concat)** | Unweighted `7420+412` sampling | — | Online share only `5.3%` | Online corrections drowned out by offline demos |
| **G1-2 (`b=0.30, m=0.50`)** | From `BASE`, `beta=0.30`, `mix=0.50`, `+5K` | `on_ref_mse=0.00005` | BC grad `14.1×` Q grad | Locked tightly to frozen `pi0.5` on narrow `412`-chunk `r1` (`0/5` `rot>60°`) |
| **G1-3 (`b=0.01, m=0.50`)** | From `BASE`, `beta=0.01`, `mix=0.50`, `+5K` | `val_exec_mse=0.01464` (`2.7×`) | `fail_Q=0.1799` (OOD inflation) | Max fail offset `0.7857`; rejected offline |
| **G1-4 (`b=0.02, m=0.50`)** | From `BASE`, `beta=0.02`, `mix=0.50`, `+5K` | `on_ref_mse=0.00335–0.00362` | `412` chunks replayed `~1,553` epochs | High-frequency sawtooth jitter (`41.1%–53.0%` intra-chunk reversal) |
| **G1-5 (`b=0.02 + smooth0.5`)** | Added 1st-diff smoothness penalty `0.5` | `on_412` `\|d2a\|=0.42°` | Whole-chunk `lift` lifted `-2.06°` | Jitter gone, but `>60°` lifted early by `5.8°` → missed grasp (**reverted**) |
| **G1-6 (`R1_FT`)** `step005000` | From `BASE`, `beta=0.08`, `mix=0.25`, `+5K` | `val_exec_mse=0.00569`, `val_ref_mse=0.00554` | `L2=6.202`, `r1` gap `+0.1234` | `r2` HIL collection: `9/10`, HIL dropped to `31.3%` (`-35.6%`), `dt=54.9 ms` |
| **G1-7 (`R2_FT`)** `step005000` | **Chained from `R1_FT`**, `beta=0.08`, `mix=0.40`, `+5K` | `val_exec_mse=0.00607`, `val_ref_mse=0.00591` | `L2=9.043`, `r2` gap `+0.2573` | `r3` `0%`-HIL blind test: `1/3` (sweet-spot OK; inner/outer+rot missed) |

*Why `G1-2` and `G2` both use `(beta=0.30, mix=0.50)` yet behave differently*: `G1-2` trained for only `+5K` steps on the narrow `r1` pool (`412` chunks, `0/5` successes at `rot>60°`), so BC anchoring dominated Q updates and reproduced the frozen `pi0.5` policy. By contrast, **Exp G2** trained `10K` steps per round from the clean `BASE` checkpoint on **6-grid spatial × rotation balanced HIL data** (`r01`: `365` transitions; `r02`: `339` transitions), providing corrective coverage outside the collapsed `pan` band without sacrificing anchor stability.

### 3.2 Root Cause A — Sawtooth Jitter at `beta=0.02` & Why `smooth_weight=0.5` Was Reverted

- Ruled out human demo jitter (`r1` intra-chunk reversal rate `0.00%–0.20%`, `|d2a|` mean `0.05–0.14 deg/step²`) and inference stalling (`r1` `75.6 ms` vs `r2` `74.3 ms` control period).
- **Actual cause**: a flat 70-D MLP Critic rewarded high-frequency ReLU perturbations (`Q_c2(jagged)=0.14493 > Q_c2(3-tap smooth)=0.14395 > Q_c2(const_shift)=0.14152`); even with `0% r1` data at `beta=0.02`, intra-chunk reversal stayed at `38.6%`. Meanwhile `state_part` norm (`26.554`) dominated `ref_part` (`1.949`), weakening reference anchoring.
- **Why `actor_smooth_weight=0.5` failed**: first-difference penalty has **zero penalty on constant chunk offsets**, and at `25× beta` it incentivized the Actor to shift entire 10-step chunks upward (`lift` `-2.06°`, `p05=-6.31°`) rather than descend onto large-rotation cubes. Reverted cleanly.

### 3.3 Root Cause B — Spatial Mode Collapse in Online Data

Measured in the grasping core zone (`shoulder_pan > 5°`, `shoulder_lift > 110°`):

| Bucket (`n` chunks) | `shoulder_pan` mean±std / `[q05, q95]` / **span** | `shoulder_lift` mean±std | `wrist_roll` mean±std / `[q05, q95]` / **span** |
| --- | --- | --- | --- |
| **`OFFLINE_TRAIN`** (`1,665`) | `32.1°±9.2°` / `[18.7°, 48.3°]` / **`29.6°`** | `123.4°±8.9°` | `45.2°±24.9°` / `[2.0°, 83.1°]` / **`81.2°`** |
| **`ONLINE_R1` all** (`233`) | `32.4°±3.2°` / `[27.3°, 38.6°]` / `11.3°` | `120.4°±5.4°` | `31.8°±17.7°` / `[9.8°, 69.9°]` / `60.1°` (`>56.3°` all `r=0`) |
| **`ONLINE_R1` success** (`73`) | `30.5°±1.9°` / `[27.2°, 33.2°]` / **`6.0°`** | `121.8°±4.6°` | `22.7°±7.6°` / `[10.1°, 31.7°]` / **`21.7°`** |
| **`ONLINE_R2` success** (`88`) | `30.7°±4.0°` / `[26.5°, 38.5°]` / **`12.0°`** | `117.8°±5.0°` | `25.4°±6.3°` / `[16.4°, 34.7°]` / **`18.3°`** (`0` eps `>47.2°`) |

All 13 positive episodes across `r1+r2` collapsed to **`1/5`** of the offline `pan` span.

### 3.4 Root Cause C — Chained Warm-Start Out-of-Band Drift

Evaluated on `267` out-of-band validation chunks (`OUT_r2_band`: `pan < 25°`, `pan > 36°`, or `wrist_roll > 48°`):

| Generation | `L2` from `BASE` | `val` (`n=890`) `ref_mse` | `OUT_r2_band` (`n=267`) `exec_mse` |
| --- | --- | --- | --- |
| **`BASE` (`b=0.30, 50K`)** | `0.000` | `0.00522` | `0.00703` (baseline) |
| **`R1_FT` (`b=0.08, m=0.25, +5K`)** | `6.202` | `0.00554` | `0.00728` (**`+3.6%`**) |
| **`R2_FT` (chained `+5K`, `m=0.40`)** | **`9.043`** | `0.00591` | **`0.00803`** (**`+14.2%`** — `3.9×` faster drift) |

---

## 4. Exp Group 2 Recovery: Clean Recipe (`3/10 → 7/10`, `0%`-HIL Eval)

Returning to upstream-aligned defaults resolved both instability and drift:
- **`beta = 0.3`**, **`batch_size = 256`**, `AdamW(lr=3e-4)`, **`50%` offline : `50%` online** equal-bucket mix (with `r=1`; avoiding `r=10` reward scaling which inflated `val_emse` to `0.01302`).
- **No chained warm-start**: every round restarts cleanly from the offline `50,000`-step AC baseline (`10,000` steps/round).
- **Offline validation check**: `r=1 + beta=0.3 + 50:50` cut human-correction error from `0.00738` to `0.00552` (**`-25.2%`**), kept `OUT_band_emse` drift at **`+0.85%`** (`0.00703 → 0.00709`), and preserved smoothness (`0.720°` vs `BASE` `0.719°`).
- **Spatial × rotation 6-grid collection**: forced balanced coverage across left/center/right × normal/high rotation.

| Round | HIL Collection Pool | Offline Re-training Mix Weights | Post-Retrain `0%`-HIL Autonomous Eval |
| --- | --- | --- | --- |
| **`r01`** | `10` HIL episodes, `365` transitions | `offline 0.50` / `r01 0.50` | **`3/10` (30%)** |
| **`r02`** | `10` HIL episodes, `339` transitions | `offline 0.50` / `r01 0.2592` / `r02 0.2408` | **`7/10` (70%)** (loss `-0.058`) |

### Real-Robot HIL Collection Videos

| `Cube2Box` HIL Collection (Exp G2 `r02`, `1.5×`) | `ScrewBulb` HIL Collection (`r01`, `3×`) |
| :---: | :---: |
| ![Evo-RLT Cube2Box HIL](../assets/evo_rlt/evo_rlt_cube2box_hil.gif) | ![Evo-RLT ScrewBulb HIL](../assets/evo_rlt/evo_rlt_screw_bulb_hil.gif) |

---

## 5. `ScrewBulb`: `Wall-OSS-0.5` Chunk-Anchor Relative-Action RLT

Multi-turn unscrewing (`50` demos, `47,093` frames @ `30 Hz`, `Wall-OSS-0.5` 12-epoch SFT `step 005892`) involves large periodic `wrist_roll` travel where absolute joint angles generalize poorly across turns. Our adapter (`vla+rl/B601_RS_over_Evo-RLT/overlay/src/evo_rlt/adapters/lerobot/policies/relative_action_processor.py` and `wall_oss_05/`) implements:

1. **Cross-frame relative arm + absolute gripper**: computes $\Delta a_{t+k} = a_{t+k} - s_t / \text{scale}$ for the 6 arm joints while excluding `gripper` (kept absolute).
2. **Zero-disk-mutation quantile stats**: leaves `meta/stats.json` and Parquet intact on disk; fits relative `q01`/`q99` in memory per `chunk_size` and embeds them into `policy_preprocessor.json` / `policy_postprocessor.json`.
3. **Locked chunk anchor & RTC disabled**: locks the start-of-chunk observation anchor during rollouts. Because `Wall-OSS-0.5` synchronous forward time (`~560 ms`) exceeds a `10`-step chunk duration (`333 ms @ 30 Hz`), **`ScrewBulb` runs with `rtc=false`** (`30 Hz` intra-chunk command cadence, **`~11.4 Hz`** effective closed-loop rate including inference pauses); anchor-reprojection support remains available for faster policies (`pi0.5`).
4. **Per-task `apply_zero_offset` flag**: fixed a cross-task bug where a legacy `Cube2Box` gripper-pad offset (`+15.96°` on gripper) was applied to `ScrewBulb` data collected in hardware-native zero coordinates, causing `109/361` steps to clamp at `270°`.

### Verified Pipeline & `0%`-HIL Autonomous Evaluation (`rlt10k_hil_b030_m50`)

| Stage | Configuration / Scale | Result |
| --- | --- | --- |
| **Stage 1: SFT** | `Wall-OSS-0.5` `step 005892` (12 epochs, `50` demos, `47,093` frames @ `30 Hz`, `chunk_size=32`, `apply_zero_offset=false`) | Hardware-native relative-action baseline (**`8/10`**, `80%`) |
| **Stage 2: RL-Token Encoder** | `10,000` steps (`num_rl_tokens=1`, `--no-encoder-output-norm`) | Frozen visual/proprio RL-Token extractor |
| **Stage 3: Transition Cache** | `45` train eps (`21,049` transitions) / `5` val eps (`2,287` transitions), `chunk_length=10`, `frame_stride=2` | Offline replay cache (`aligned_chunk_transitions_v2`) |
| **Stage 4: Offline Chunk AC** | `50,000` steps (`beta=0.3`, pure offline) | Clean offline AC baseline |
| **Stage 5–6: HIL → Offline Re-train → Eval** | `rlt10k_hil_b030_m50` (`beta=0.3`, `50:50` mix; `10` HIL corrective episodes, **`rtc=false`**, `~11.4 Hz` closed-loop) | **`0%`-HIL autonomous eval `r01`: `10/10`** (`n=10` pilot; no HIL-DAgger baseline) |

---

## 6. Real-Robot Systems Engineering & Restored Safety Guardrails

| Issue | Quantitative Symptom | Root Cause | Fix & Verified Result |
| --- | --- | --- | --- |
| **Duplicate `pi0.5` forward in `online_replay`** | `~74.3 ms/frame` with double `~230 ms` stalls | `select_action` and `online_replay.on_frame` both ran `pi0.5` on chunk boundaries | Single-use cache reuse (`consume_cached_replay_observation`): **`74.3 → 54.91 ms`** mean (`33.40 ms` median) |
| **Terminal residual chunk zero-padding** | Normalized action jump up to **`1.002`** | `exec_chunk[actual:] = 0.0` maps to mid-workspace angle in `[-1, 1]` | Last-frame hold repeat: jump error reduced to **`0.000000`** across all 10 truncated chunks |
| **Sync stalls during RTC / HIL takeover** | `~200–460 ms` frame hitches & MP4 frame drops | `encode_replay_observation` ran synchronously inside `30 Hz` loop; `inference_mode` blocked RTC grads | `defer_encoding=True` (CPU-only action norm during loop; `B=8` batch encode after homing) + `torch.inference_mode(False)`: real-time max **`1.65 ms`**, `0` double stalls, `1.35 s` post-episode batch encode |
| **Zero-pose deadzone stalling** | Up to `421` frames stuck near `[0]*7` | Median `24`-frame reaction pause in demos caused `10`-step chunks to truncate before leaving zero | One-shot `arm_startup_warmup` (`35` initial steps until normalized disp `>= 0.12`) + `_rtc_active_worker_generation` isolation; escaped deadzone at frame `28` |
| **Dual-CAN leader table collision** | Leader hit table at `~118°` when following follower (`125°–137.9°`) | Isomorphic arms share hardware geometry; official gravity comp reduced `mit_kp` and sagged | Park leader at `[0]*7` during policy; align on `SPACE` takeover via `leader_table_safe_target(..., min_z_m=0.055)`: max jump **`0.022°`** |
| **Slow `Wall-OSS-0.5` HIL loop (`7.4–7.5 Hz`)** | `[9, 2, 9, 2]` RTC starvation + `55.6 ms` dequeue frames | `~560 ms` forward > `333 ms` `10`-step chunk; lazy tokenizer gated on `rtc_config != null` | Disable RTC for `Wall-OSS-0.5` short chunks + unconditional `_lazy_inference=True` + ref-preserve tokenizer in `_clone_rtc_batch`: dequeue median **`55.6 → 1.54 ms`** (`~11.4 Hz` est., `1.54×` speedup) |
| **Fail-closed safety guardrails** | Lab bringup relaxations bypassed `validate_mit`, `mode==0`, `inhibit`, identity & tracking checks | Temporary debug relaxations left in overlay files | Restored all 6 fail-closed guardrails (`driver_limits.py`, `disabled_startup.py`, `lifecycle.py`, `access.py`, `registered_arm.py`, `dual_control.py`), RobStride `6533.6°C` sentinel filter, `front_home`/gripper stall abort, and unified `B601_CAN_LOCK_PATH` |
| **Conda `libstdc++` / OpenSSL `ssh` clash** | Global `LD_LIBRARY_PATH` broke system `ssh` | Conda `libssl` shadowed host libraries | `_build_backend.py` injects `.pth` using `ctypes.CDLL(..., RTLD_GLOBAL)` for `libstdc++.so.6` only — zero `LD_LIBRARY_PATH` pollution |
| **Accidental `←` retry after `r` commit** | Could not discard previous episode after pressing `r` | Commit executed immediately on `r` | `defer_save_until_next_r=True` delays disk/buffer commit until next `r` or exit |
