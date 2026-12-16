# FurFund Edge — Zero-Server Digital Fundraising Engine for PetFinder.my

**Competition:** PetFinder.my — AI Fur Good ($50,000 USD Kaggle Hackathon)

**Live Demo:**

https://furfund-edge.pages.dev

**Embeddable PetFinder.my Listing Widget:**

https://furfund-edge.pages.dev/?embed=1

**Public Kaggle ML Training & Validation Notebook:**

https://www.kaggle.com/code/webinstudiokr/furfund-edge-ml-pipeline

**Open-Source Repository:**

https://github.com/webinstudio-plugins/furfund-edge-petfinder

---

## Executive Summary

**FurFund Edge** is a 100% browser-native, zero-server AI digital fundraising platform built for **PetFinder.my** and Malaysian animal shelters. Instead of burning small-ticket RM 8–35 charity donations on recurring cloud GPU/LLM inference fees (`$18.50+ / 1,000 MAU`), FurFund Edge runs **three production-validated, CPU-trained LightGBM + Ridge/Logistic models** directly inside the supporter's browser from just **177.1 KB raw (`42.2 KB` gzipped)** of static JSON artifacts hosted on Cloudflare Pages at **`$0.00 / 1,000 MAU`**.

Every fundraising loop routes funds with transparent ledger accounting: **85% Direct Shelter & Rescuer Care Ledger** and **15% PetFinder.my Platform Sustainability**, with **0.00% AI server burn**.

### Four Judge-Ready Interactive Workspaces

1. **PawStudio Portrait & Shelter Twin (`Premium Feature Award · $5K`):**
   - Upload any local pet photo (`.jpg`, `.png`, `.webp`) or test 4 Malaysian shelter presets (`Kopi`, `Oyen`, `Batu`, `Teh Tarik`) completely in-browser with zero image upload to any server.
   - Instant `<10ms` **Model 2** inference: 42 deterministic Canvas pixel features, 6 calibrated photo composition diagnostics (`Blur`, `Subject Focus`, `Eyes`, `Near`, `Occlusion`, `Collage`), blended `Pawpularity` score (`1–100`) & empirical percentile across `9,912` real PetFinder.my photos, live Before/After `<canvas>` studio enhancement re-scoring, downloadable `1080×1080` PNG PetFinder.my Care Card, cosine-matched **Shelter Twin** prototype, and simulated Malaysian Pay-What-You-Want checkout (`RM 8 / RM 18 / RM 35` — FPX / ToyyibPay / Stripe MYR Sandbox).
2. **Care-Gap Urgency Ledger & Counterfactual Simulator (`Main Track · $20K`):**
   - Full interactive Malaysian rescue profile editor backed by **Model 1** (`14,993` listings, 5-Fold `GroupKFold` by `RescuerID`).
   - Outputs Platt-calibrated `P(Long-Stay ≥ 100d)`, `E[Stay Days]`, monthly Malaysian food/litter & medical care-gap estimates (`MYR`), interactive What-If Care Funding toggles (`PawStudio 5-Photo Boost`, `Enrich Story`, `Deworming`, `Medical Verification`) with `RM / Shelter-Day Saved`, and an explicit **Observational Confounding & Simpson's Paradox** age-stratified table explaining reverse-causality shelter tenure bias on sterilization.
3. **Bot-Resilient Sponsor Matching Pool (`Community Engagement Award · $5K`):**
   - Simulated Malaysian pet-brand sponsor pool (*KibbleCare MY × Selangor VetCare — RM 2,500 Pool*) protected live by **Model 3** (`ROC-AUC 0.9970`, strict `1.0%` organic donor FPR cap).
   - Tracks passive live browser session telemetry + lightweight Web Crypto proof-of-work to score the user's live session (`ALLOW` / `CHALLENGE` / `BLOCK`) AND provides a one-click **50-Session Bot-Farm Stress Test** across 5 adversarial bot archetypes (`headless_click_farm`, `burst_replay_script`, `duplicate_photo_farmer`, `proxy_rotated_fast_clicker`, `inhuman_timing_form_filler`) plus organic donors.
4. **PetFinder.my Widget & `$0.00 / 1K MAU` Economics (`Budget Deployment Award · $5K`):**
   - Live `?embed=1` compact listing sidebar widget preview + copyable 1-line `<iframe>` embed snippet.
   - Interactive **10,000-Trial Monte-Carlo Fundraising-vs-Cost Lab** (`Conservative RM 1,447`, `Base Case RM 3,244`, `Optimistic RM 6,374` net per 1,000 MAU) comparing `$0.00` Cloudflare Pages static hosting and `$0.04` optional KV audit logging against `$18.50 / 1K MAU` cloud GPU/LLM stacks, plus a 2×2 high-DPI validation chart gallery.

---

## Verified ML Validation Summary (CPU-Only, Zero Leakage)

All models were trained strictly on CPU in `scripts/train_export_furfund.py` and `notebooks/furfund_edge_kaggle_notebook.ipynb` without GPU/CUDA.

| Model | Dataset & Validation Scheme | Primary Metric (OOF) | Baseline Comparison | Exported Size |
|---|---|---|---|---|
| **Model 1: Shelter Long-Stay Urgency** | `petfinder-adoption-prediction` (`N = 14,993`, `5,595` rescuers) · 5-Fold `GroupKFold(RescuerID)` | **ROC-AUC 0.7363** (±0.0059) · PR-AUC 0.5183 · Platt **ECE 0.0070** · Brier 0.1723 · Stay Days MAE 46.36d | Prior AUC 0.5000 · Demo LogReg AUC 0.6991 (Brier 0.1814) | `82.6 KB` raw |
| **Model 2: Browser Pawpularity Vision** | `petfinder-pawpularity-score` (`N = 9,912` real photos) · 5-Fold StratifiedKFold (10 quantiles) | Stage 2A OOF AUC: **Collage 0.9685**, **Near 0.8110**, **Subject Focus 0.7897**, **Occlusion 0.7275**, **Blur 0.6941**, **Eyes 0.6045** · Stage 2B RMSE **20.4525**, **+8.29 pts** Top-vs-Bottom Decile Lift | Constant Mean RMSE 20.5912 · 12 Human Meta-Flags RMSE 20.5898 | `79.0 KB` raw |
| **Model 3: Anti-Bot Sponsor Guard** | Synthetic + literature-grounded adversarial benchmark (`N = 20,000` sessions, 70% organic / 30% 5 bot archetypes) · 5-Fold StratifiedKFold | **ROC-AUC 0.9970** · PR-AUC 0.9938 · **94.48% Bot Recall** at **1.00% Organic Donor FPR** (`RM 8,503.50 / RM 9,000` attack exposure blocked) | Rule Heuristic Recall 32.00% · L2 LogReg Recall 84.95% | `15.5 KB` raw |
| **Combined Edge Bundle** | 3 static JSON files served from Cloudflare Pages CDN | **100% In-Browser Inference (`<10ms`)** | Cloud GPU + LLM stack (`$18.50 / 1K MAU`) | **`177.1 KB` raw / `42.2 KB` gzipped** |

### Bit-Exact Python-to-TypeScript Inference Parity

`tests/ml-parity.test.ts` and `tests/edge-invariants.test.ts` run in CI (`npm test`) against 25 synthetic parity vectors (`tests/fixtures/parity_vectors.json`) including zlib-compressed synthetic `128×128` RGB pixel arrays with SHA-256 verification:

- **39 / 39 Vitest tests passing**
- **Model 1 (10 profiles × 40 features + logit + prob + stay days):** max `|diff|` = `4.87e-9`
- **Model 2 (5 synthetic 128×128 RGB frames × 42 pixel features + 6 diagnostics + GBDT/Ridge Pawpularity + Shelter Twin cosine):** max `|diff|` = `4.97e-7`
- **Model 3 (10 telemetry sessions × raw logit + bot prob + exact decision):** max `|diff|` = `4.31e-9`

---

## `$0.00 / 1K MAU` Unit Economics (10,000-Trial Monte Carlo)

Modeled at `4.45 MYR / USD` after Malaysian FPX/Stripe MYR cash gateway fees (`2.5% + RM 1.00` per cash checkout; `RM 0` gateway fee on lump-sum brand sponsor pools):

| Scenario (per 1,000 MAU) | Net Raised (MYR) | Net Raised (USD) | P10 – P90 Range (MYR) | 85% Shelter Care | 15% PetFinder.my Ops | Infra Burn (Static Pages) |
|---|---:|---:|---:|---:|---:|---:|
| **Conservative** | `RM 1,446.68` | `$325.10` | `RM 1,158 – RM 1,741` | `RM 1,229.68` | `RM 217.00` | **`$0.00` (`0.00%`)** |
| **Base Case** | `RM 3,243.75` | `$728.93` | `RM 2,705 – RM 3,805` | `RM 2,757.19` | `RM 486.56` | **`$0.00` (`0.00%`)** |
| **Optimistic** | `RM 6,373.97` | `$1,432.35` | `RM 5,397 – RM 7,385` | `RM 5,417.88` | `RM 956.10` | **`$0.00` (`0.00%`)** |

Optional Cloudflare Workers KV receipt logging adds `$0.04 / 1,000 MAU` (`0.0055%` of Base Case net funds raised), compared to `$18.50 / 1,000 MAU` for typical cloud GPU/LLM charity applications.

---

## Local Development & Verification

Requires Node.js 20+ (verified on Node 22 & Node 24).

```bash
npm ci
npm test
npm run build
npm run preview
```

On Windows PowerShell, use `npm.cmd` and `npx.cmd`:

```powershell
npm.cmd ci
npm.cmd test
npm.cmd run build
npm.cmd run preview
```

Open the printed local URL for the full 4-workspace app, or append `?embed=1` to inspect the standalone PetFinder.my listing widget.

---

## Data Compliance, Simulation & License Disclosure

- **Competition Data Protection (Rule 4b):** Zero raw rows, descriptions, rescuer IDs, or real photographs from the PetFinder.my Kaggle datasets are committed to this repository or deployed to the web app. Only compact trained model weights (`public/models/*.json`), 4 freshly generated non-competition sample portraits (`public/assets/pets/*.jpg`), 4 aggregate validation charts (`public/charts/*.png`), and 100% synthetic parity test vectors (`tests/fixtures/parity_vectors.json`) are included.
- **Simulated Payments & Sponsor Pools:** Payment checkouts (`FPX / ToyyibPay / Stripe MYR Sandbox`), transaction receipts, and the *KibbleCare MY × Selangor VetCare* RM 2,500 sponsor pool are clearly labeled in-memory simulations for hackathon demonstration. Model 3 anti-bot telemetry validation uses a transparently documented synthetic adversarial benchmark (`N = 20,000`).
- **Licensing:**
  - Source code (`src/`, `tests/`, `scripts/`, `notebooks/`, build configuration) is released under the **MIT License** (see `LICENSE`).
  - Written documentation, editorial analysis, and validation charts are released under **CC BY 4.0** (Creative Commons Attribution 4.0 International).

## Walkthrough Video

https://youtu.be/OjxiuP2D0yM
