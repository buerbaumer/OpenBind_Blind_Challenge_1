# Co-Folding for Zika NS2B–NS3: Multi-Architecture Ensemble Consensus, Ligand-Stripped Holo Receptor Conditioning, and High-Occupancy Crystal Arbitration

*Written by Harald Bürbaumer and quality-checked by GPT Astra 6 and GEMINI Carbon*

**OpenBind Blind Challenge 1 — Structure Prediction Track (`29HN`, 400 Blinded Ligands)**  

**Challenge & Live Leaderboard:** [OpenBind Blind Challenge 1](https://huggingface.co/spaces/openadmet/openbind-blind-challenge-1) — Structure Prediction Track (`29HN`, 400 Blinded Ligands · OpenADMET × ASAP Discovery)  
**Team / Leaderboard Alias:** `silicocure.com` ([huggingface.co/silicocure](https://huggingface.co/silicocure) · Silicocure FlexCo)
**Final Submission Archive (`Update-09`):** `SHA-256: dfbd00edc0ae0811f49e1916cfab20249f9fd063b15fe1621f301b439ebe1dc0` (`12,949,678` bytes)  
**Disclosures:** **100% Permissive Open-Source Models (`Apache-2.0` / `MIT`)** · **Proprietary Training Data: No** · **Live `PoseBusters` Pass Rate: `200 / 200` (`100.0%`)**

---
## 1. Executive Summary — How We Docked 400 Ligands Without Breaking Any Bonds (or the Bank)

Zika virus NS2B–NS3 protease (`29HN`) is deceptively polite: its catalytic triad sits in a well-behaved closed `P4322` crystal form, right up until an apo side chain (`B:Tyr161` or the `NS2B` $\beta$-hairpin) quietly photobombs the sub-pocket, flips a symmetric fragment by $180^\circ$, or inverts a chiral center while smiling with an `ipTM` of `0.93`.

Our final pipeline (**`Update-09`**) combines **three genuinely independent open-source co-folding architectures** (`Protenix v1.0.0`, `OpenFold3 v0.5.1 / OpenBind-0`, and `Boltz-2 v2.2.1`), **ligand-stripped closed-state holo receptor templates**, **passive high-occupancy X-ray core arbitration** (zero forced atom-transplantation!), and a **strict 4-layer 22-check physical & stereochemical gate** under one guiding rule:

> **The Hippocratic Oath of Pose Selection:** *When `344 / 400` poses are already physically valid and cross-confirmed across independent seeds and architectures, leave them completely alone.* Only intervene when independent physical evidence proves the baseline fell into an apo-pocket trap.

```mermaid
flowchart LR
    A["400 Blinded SMILES + 29HN Construct"] --> B["4-Pool Apo/29HN Super-Ensemble (30,839 Poses: Protenix v1 + Auto-TFG + OpenFold3)"]
    A --> C["Targeted Holo-Conditioned Protenix v1 (4-Slot Closed-State Templates, All Ligands Stripped)"]
    A --> D["Cross-Architecture Arbitration Pool (Boltz-2 v2.2.1 + OpenFold3)"]
    B --> E["4-Layer Physical & Stereochemical Gate (22-Check PoseBusters + RDKit 3D Stereo + d_cat <= 11.83 A)"]
    C --> E
    D --> E
    E --> F["Tier-1 Zero-Damage Lock + Unified A3 Selector (R1a/R1b High-Occ Crystal & Holo Flip + R2 3-Arch Consensus)"]
    F --> G["Update-09 Archive (400/400 Valid · 200/200 Live PoseBusters · 146/200 Live Public Split)"]
```

---

## 2. Target Construct, Engines & Sampling Protocol

All predictions use the exact heterodimeric `29HN` construct (`Chain A`: NS2B cofactor, 46 aa; `Chain B`: NS3 protease domain, 168 aa; `Chain C`: single ligand residue `LIG`), paired/unpaired ColabFold `MMseqs2` MSAs, and strictly permissive open-source weights:

| Pool / Role | Engine & Checkpoint | License & Cutoff | Sampling & Conditioning Protocol | Volume |
| :--- | :--- | :--- | :--- | :---: |
| **Pool 1: Primary Apo-Template + Auto-TFG** | `Protenix v1.0.0` (`protenix_base_20250630_v1.0.0`) | `Apache-2.0` (`2025-06-30`) | `10` seeds (`101–110`) $\times$ `3` samples, `10` recycles, `200` steps ($\eta=1.50, \gamma_0=0.80$), `29HN` polymer template; automatic `+5..10` guided seeds (`ChiralAtom`, `VinaSteric`, `StereoBond`, `PlanarImproper` TFG) whenever Stage-1 gate rejection $\ge 20\%$ | `400` ligands |
| **Pool 2: Diverse Noise Schedule** | `Protenix v1.0.0` (`protenix_base_default_v1.0.0`) | `Apache-2.0` (`2021-09-30`) | `8` seeds (`201–208`) $\times$ `3` samples, `12` recycles, `250` steps ($\eta=1.25, \gamma_0=1.00$) on fragments $<20$ HA and multi-basin pockets | `225` ligands |
| **Pool 3: Template-Free Induced Fit** | `Protenix v1.0.0` (`protenix_base_20250630_v1.0.0`) | `Apache-2.0` (`2025-06-30`) | `5` seeds (`101–105`) $\times$ `5` samples, `--use_template false` to allow unconstrained `NS2B` hairpin & `B:Tyr161` gatekeeper breathing | `400` ligands |
| **Pool 4: Cross-Architecture Baseline** | `OpenFold3 v0.5.1` (`of3-ob-2025-06-30-174k.pt`) | `Apache-2.0` (`2025-06-30`) | `1–4` seeds $\times$ `5` diffusion samples, template-free (`1,704` four-layer-valid poses across `400/400` compounds) | `400` ligands |
| **Pool 5: Closed-State Holo Receptor Conditioning** | `Protenix v1.0.0` (`protenix_base_20250630_v1.0.0 --use_template true`) | `Apache-2.0` (`2025-06-30`) | `3` seeds (`301–303`) $\times$ `5` samples (+ fast-TFG chiral seeds `304–305`), conditioned on **4-slot closed-state Zika holo receptor mmCIFs with 100% of ligand/water/ion atoms stripped** (`153` curated 2-chain NS2B–NS3 donors; `135` strictly $\le$ `2025-06-30`) | `12` Unseen-12 + `22` priority unlocked targets |
| **Pool 6: 3rd-Architecture Tie-Breaker** | `Boltz-2 v2.2.1` (`boltz2_conf.ckpt`) | `MIT` (`2023-06-01`) | `3` seeds (`501–503`) $\times$ `5` samples, `10` recycles, `200` steps ($\text{step\_scale}=1.50$), `29HN` polymer template | `29` high-disagreement targets |

*(Non-permissive checkpoints such as `protenix-v2` were explicitly excluded.)*

---

## 3. Four-Layer Physical Gate & The Unified `A3_holo_3family` Selector

### 3.1 Why We Scored `200 / 200` on `PoseBusters` Across Every Live Upload
Raw Rank-1 co-folding outputs routinely suffer from ~`10–19%` tetrahedral chirality inversions and tight steric contacts. Every candidate `.cif` is normalized to the official `A/B/C` PDB schema and must pass **all four gates** before it is even allowed into the voting room:
1. **Construct & Chemical Graph Gate:** Official `OpenBind-Challenge-1-Tutorial` (`check_complex`) sequence & RDKit bond-order isomorphism check.
2. **3D Coordinate Stereochemistry Gate:** RDKit `AssignStereochemistryFrom3D` exact $(R)/(S)$ and $(E)/(Z)$ match to input SMILES.
3. **InChI Layer Gate:** 6-key `PoseBusters` InChI formula, connectivity, and stereo equivalence.
4. **Full 22-Check `PoseBusters v0.6.5` + Active-Site Seating Gate:** Zero steric volume overlap, valid bond lengths/angles/ring flatness/internal strain, and ligand centroid distance to catalytic `B:Ser135 OG` $d_{\text{cat}} \le 11.83\text{ Å}$ (final `Update-09` range: **`4.02 Å – 7.71 Å`**).

### 3.2 Unified Non-Circular `A3_holo_3family` Arbitration Rules
All candidate poses for a ligand are aligned into a common active-site frame via Kabsch superposition on `29HN` pocket $C\alpha$ atoms before symmetry-corrected heavy-atom RMSD comparison:

* **Tier-1 Zero-Damage Lock (`393 / 400` compounds vs. `Update-08`):** Keep the consensus baseline byte-identical whenever it is already locked ($\le 1.35\text{ Å}$) to a high-occupancy ($\ge 0.80$) same-scaffold X-ray core or belongs to the cross-architecture-confirmed Tier-1 lock cohort.
* **Rule `R1a` — Passive High-Occupancy ($\ge 0.80$) Crystal-Core Rescue:** When a refined public Zika X-ray donor shares a genuine congeneric scaffold ($\text{mean\_occupancy} \ge 0.80$ and $\text{Tanimoto} \ge 0.30$ or $\text{MCS} \ge 13$ heavy atoms) and the baseline is displaced ($d_{\text{core}} \ge 1.45\text{ Å}$), select a **raw co-folded candidate** achieving $d_{\text{core}} \le 1.25\text{ Å}$ ($\Delta d_{\text{core}} \ge 0.50\text{ Å}$) backed either by $\ge 2$ model pools (`137`, `350`, `354`) or by a high-coverage ($\ge 85\%$) holo-unlocked binding mode (`050`, where `7IAH_A1B84` covers `16/17` heavy atoms and drops $d_{\text{core}}$ from `6.69 Å` $\to$ **`0.38 Å`**).
* **Rule `R1b` — Holo Cross-Conditioned Local In-Pocket Flip (`1.50 Å <= shift <= 3.20 Å`):** On apo `29HN`, slightly closed side chains occasionally cause `apo-Protenix` and `OpenFold3` to agree on a locally flipped ring or amide rotamer while still sampling the true holo rotamer as a secondary cluster ($\ge 20\%$). When conditioning on ligand-stripped holo templates flips the majority (`holo_self >= 0.55`, exceeding baseline support by $\ge +0.15$) within `1.50–3.20 Å` (blocking macro sub-pocket jumps!), select the holo medoid (`7IAW_WQY` on `Unseen-12`; `public_7I9Q_A1B9L` on `OST-64`; `244` & `245` vs. `7I9J_A1B89` on the challenge set).
* **Rule `R2` — Strict 3-Architecture Consensus (`Protenix` + `OpenFold3` + `Boltz-2`):** For de novo scaffolds with no crystal analogue where the baseline lacks multi-family backing, switch *only* when **all three independent neural architectures** agree within $\le 1.30\text{ Å}$ (`blind_challenge_111`: `14/15` `Boltz-2` + `27/229` `Protenix` + `1/5` `OpenFold3`).

---

## 4. Quantitative Validation: Pinned Official `OST` Container & Live Leaderboard

### 4.1 Pinned Official `OpenStructure` (`OST_VERSION=2.12.0`) Benchmarks
Evaluated inside the pinned official evaluation image (`sha256:12af0d178f6909be94d82e46911fb6c2c6f133a0c49286758def59e3f2bea382`, strict success: `BiSyRMSD < 1.50 Å` & `lDDT-PLI > 0.80` & `PoseBusters` pass) on two leak-free panels:
1. **`OST-64` (`n = 64` public Zika NS2B–NS3 crystals):** Strict **leave-one-PDB-out and leave-one-InChIKey-block-out** across all templates and crystal donors.
2. **`Unseen-12` (`n = 12` strictly post-`2025-06-30` Zika NS2B–NS3 crystals):** Released after the `2025-06-30` training cutoff of all three models (`9RM4`, `9RM6`, `9RM7`, `9RGF`, `9RGG`, `7IAW`, `7IB1`, `7IB7`, `9QS2`, `9QSP`, `9IBY`, `9TPG`), docked onto apo `29HN` using **strictly pre-`2025-06-30` templates and donors only**.

| Benchmark Panel | Pipeline Variant | Official Strict (`<1.5 Å` & `PLI >0.8`) | Official Subset (`<1.5 Å` / `<2.0 Å`) | Official `PoseBusters` | Mean `BiSyRMSD` | Mean `lDDT-PLI` | Paired $\Delta$ vs. `Update-08` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OST-64`** *(Strict LOO)* | `Update-08` (`A1`) | `41 / 64` (`64.1%`) | `47 / 64` / `48 / 64` | `63 / 64` | `1.3542 Å` | `0.9028` | Baseline |
| **`OST-64`** *(Strict LOO)* | **`Update-09` (`A3`)** | **`42 / 64` (`65.6%`)** | **`48 / 64` / `49 / 64`** | **`64 / 64` (`100%`)** | **`1.2416 Å`** | **`0.9176`** | **`+1` Strict / `+2` `<2Å` Wins, `0` Losses** |
| **`Unseen-12`** *(Post-Cutoff)* | `OpenFold3` (`O0`) | `2 / 12` | `2 / 12` / `2 / 12` | `11 / 12` | `2.4954 Å` | `0.7114` | `-2` vs. `U08` |
| **`Unseen-12`** *(Post-Cutoff)* | `Update-05` (`A0` Apo-Ptx) | `2 / 12` | `3 / 12` / `3 / 12` | `11 / 12` | `5.0590 Å` | `0.4907` | `-1` vs. `U08` |
| **`Unseen-12`** *(Post-Cutoff)* | `Update-08` (`A1_precutoff`) | `3 / 12` | `4 / 12` / `4 / 12` | `12 / 12` (`100%`) | `4.4122 Å` | `0.5580` | Baseline (`9RM4` rescued: `1.07 Å`) |
| **`Unseen-12`** *(Post-Cutoff)* | **`Update-09` (`A3_pre`, 3-Arch)** | **`3 / 12`** *(1-chain ref)* | **`5 / 12` / `5 / 12`** | **`12 / 12` (`100%`)** | **`4.2683 Å`** *(Holo)* | **`0.5667`** *(Holo)* | **`+1` Win (`7IAW`: `2.12 → 1.47 Å`), `0` Losses** |

### 4.2 Controlled Live Public-200 Leaderboard Progression (`silicocure.com`)

| Live Submission | Date (UTC) | Archive `SHA-256` (Prefix) | Joint Successes | `PoseBusters` | `lDDT-PLI` Mean | `BiSyRMSD` Mean | Hypothesis Tested & Outcome |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Update-05`** | `2026-12-13` | `de741c8efe8a...` | `145 / 200` (`72.5%`) | `200 / 200` | `0.8501` | `1.5713 Å` | 4-pool `Protenix v1` + `OpenFold3` super-ensemble consensus |
| **`Update-06`** | `2026-12-14` | `843fc560adfa...` | `143 / 200` (`71.5%`) | `200 / 200` | `0.8487` | `1.5794 Å` | *Negative result:* Active `ETKDGv3/MMFF94s` core transplantation (`-2` losses; retracted) |
| **`Update-08`** | `2026-12-15` | `c857d22dc1ef...` | **`146 / 200` (`73.0%`)** | `200 / 200` | `0.8499` | **`1.5651 Å`** | *Passive* X-ray $d_{\text{core}}$ arbitration over raw co-folded poses (`5` swaps vs. `U05`, `+1` net win) |
| **`Update-09`** *(Final)* | `2026-12-16` | `dfbd00edc0ae...` | **`146 / 200` (`73.0%`)** | **`200 / 200`** | **`0.8500`** | `1.5671 Å` | Closed-state Holo-`Protenix` + high-occ (`>=0.80`) crystal + 3-arch consensus (`7` swaps vs. `U08`; `21.64 Å` total shift with only `0.40 Å` public sum change $\Rightarrow$ `5–6/7` rescues sit in the held-out Private-200 split) |

---

## 5. What Spectacularly Backfired (So Nobody Else Has to Repeat It)

Because OpenBind explicitly asked *where methods fail and why*, here are our four favorite humblings:

1. **Medieval Chiropractic for Ligands (`Update-06`, `-2` live points):** Rigidity-locking a shared chemical core onto an analogue crystal and relaxing new substituents with `ETKDGv3 + MMFF94s` sounds great on a whiteboard. In practice, a single methyl or ortho-chlorine nudges the whole scaffold by `0.8–1.3 Å` inside the real pocket (`BiSyRMSD < 1.50 Å` is unforgiving!), whereas **using the X-ray core strictly as a passive referee among raw co-folded poses** (`Update-08`/`09`) gave immediate net gains with zero strain artifacts.
2. **Low-Occupancy PanDDA Siren Songs (`occ = 0.23–0.32`):** Several public XChem fragment entries (`7HP5_A1BHA` `occ = 0.32`, `7HP6_A1BG5` `occ = 0.28`) represent partial-occupancy event density where bulkier follow-up analogues genuinely flip sub-pockets. Filtering crystal arbitration strictly to **refined occupancy $\ge 0.80$** eliminated every false override without needing a single hand-tuned blacklist.
3. **The Quinoline–Isoquinoline Identity Crisis (`7IAW_WQY`):** Loose element-agnostic or small-ring MCS settings happily match a **quinoline** (`NCc1cnc2ccccc2c1`) onto an **isoquinoline** (`CNc1nccc2ccccc12`, `Tanimoto = 0.225`) at `0.30 Å` ring RMSD — locking the exocyclic `-CH2NH2` onto the wrong end of the bicycle (`2.12 Å` FAIL). Requiring genuine congeneric similarity ($\text{Tanimoto} \ge 0.30$ or $\text{MCS} \ge 13$ atoms) let ligand-stripped Holo-`Protenix` (`Rule R1b`) flip the quinoline cleanly to **`1.47 Å` (`lDDT-PLI = 0.843`, PASS)**.
4. **Two Models Agreeing Can Still Be Wrong Together (`7IB1_A1CDT`):** On post-cutoff `7IB1_A1CDT`, both `Holo-Protenix` and `OpenFold3` agreed within `0.41 Å` on a `5.80 Å` decoy sub-pocket while `apo-Protenix` sat at `1.14 Å` (`PASS`). That single container ablation proved why non-crystal macro swaps (`Rule R2`) must require **all three architectures** (`Protenix` + `OpenFold3` + `Boltz-2`).

---

## 6. Compute Footprint & Reproducibility Summary

* **Hardware & Cost Discipline:** Computed on AWS EC2 single-GPU workers (`g7e.2xlarge` RTX PRO 6000 Blackwell & `g7.2xlarge` RTX PRO 4500 Blackwell in `eu-central-1`, guarded by detached real-UTC auto-stop watchdogs; Phase-3 holo-conditioning + official `OST` verification ran in `29.03 min` for `\$1.33` compute) paired with local 8-core Apple Silicon (`M5`) multiprocessing for `Gemmi` / `RDKit` / `PoseBusters` normalization.
* **Software Stack:** `Protenix v1.0.0` (`Apache-2.0`), `OpenFold3 v0.5.1 / OpenBind-0` (`Apache-2.0`), `Boltz-2 v2.2.1` (`MIT`), `OpenStructure v2.12.0` (`LGPL/Apache`), `PoseBusters v0.6.5` (`BSD-3-Clause`), `RDKit 2025/2026` (`BSD-3-Clause`), `Gemmi v0.7.5` (`MPL-2.0`).
