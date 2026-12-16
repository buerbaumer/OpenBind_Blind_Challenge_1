# Co-Folding for Zika NS2B–NS3: Multi-Architecture Ensemble Consensus, Ligand-Stripped Holo Receptor Conditioning, and High-Occupancy Crystal Arbitration


*Written by Harald Bürbaumer and quality-checked by GPT Astra 6 and GEMINI Carbon*


**Challenge & Live Leaderboard:** [OpenBind Blind Challenge 1](https://huggingface.co/spaces/openadmet/openbind-blind-challenge-1) — Structure Prediction Track (`29HN`, 400 Blinded Ligands · OpenADMET × ASAP Discovery)  
**Team / Leaderboard Alias:** `silicocure.com` ([huggingface.co/silicocure](https://huggingface.co/silicocure) · Silicocure FlexCo)  
**Final Submission Archive (`Update-09`):** `SHA-256: dfbd00edc0ae0811f49e1916cfab20249f9fd063b15fe1621f301b439ebe1dc0` (`12,949,678` bytes)  
**Disclosures:** **100% Permissive Open-Source Models (`Apache-2.0` / `MIT`)** · **Proprietary Training Data: No** · **Live `PoseBusters` Pass Rate: `200 / 200` (`100.0%`)**

---
<img width="2700" height="3600" alt="image" src="https://github.com/user-attachments/assets/b1f3304a-00ca-4a7a-91e8-dd046a3fcf6b" />

*picture 1: Title and Marketing View*
---

## 1. Executive Summary

Predicting protein–ligand complex structures for Zika virus NS2B–NS3 serine protease (`29HN`) across 400 diverse fragments and lead-like compounds from an apo reference structure requires resolving active-site conformational gating (`B:Tyr161` side-chain switching and `NS2B` cofactor $\beta$-hairpin breathing), $180^\circ$ rotational ambiguity in compact scaffolds, and stereochemical inversion modes that frequently retain high neural interface confidence (`ipTM > 0.90`).

Our final submission (**`Update-09`**) integrates **three independent open-source co-folding architectures** (`Protenix v1.0.0`, `OpenFold3 v0.5.1 / OpenBind-0`, and `Boltz-2 v2.2.1`), **ligand-stripped closed-state holo receptor template conditioning**, **passive high-occupancy X-ray core arbitration** over unrestrained co-folded poses, and a **four-layer 22-check physical and stereochemical validity gate**:

> **Conservative Zero-Regression Selection Principle:** *Baseline consensus predictions are preserved byte-identically across all `344 / 400` compounds already confirmed by physical validity checks and cross-seed/cross-architecture agreement; pose updates are restricted to pre-defined unlocked compounds backed by high-occupancy (`>= 0.80`) crystallographic core alignment or three-architecture consensus.*

```mermaid
flowchart LR
    A["400 Blinded SMILES + 29HN Construct"] --> B["4-Pool Apo/29HN Super-Ensemble (30,839 Poses: Protenix v1 + Auto-TFG + OpenFold3)"]
    A --> C["Targeted Holo-Conditioned Protenix v1 (4-Slot Closed-State Templates, All Ligands Stripped)"]
    A --> D["Cross-Architecture Arbitration Pool (Boltz-2 v2.2.1 + OpenFold3)"]
    B --> E["4-Layer Physical & Stereochemical Gate (22-Check PoseBusters + RDKit 3D Stereo + d_cat <= 11.83 A)"]
    C --> E
    D --> E
    E --> F["Tier-1 Zero-Regression Lock + Unified A3 Selector (R1a/R1b High-Occ Crystal & Holo Flip + R2 3-Arch Consensus)"]
    F --> G["Update-09 Archive (400/400 Valid · 200/200 Live PoseBusters · 146/200 Live Public Split)"]
```

---

## 2. Target Construct, Engines & Sampling Protocol

All predictions use the heterodimeric `29HN` construct (`Chain A`: NS2B cofactor, 46 aa; `Chain B`: NS3 protease domain, 168 aa; `Chain C`: single ligand residue `LIG`), paired and unpaired ColabFold `MMseqs2` multiple sequence alignments, and permissive open-source model weights:

| Pool / Role | Engine & Checkpoint | License & Cutoff | Sampling & Conditioning Protocol | Coverage |
| :--- | :--- | :--- | :--- | :---: |
| **Pool 1: Primary Apo-Template + Auto-TFG** | `Protenix v1.0.0` (`protenix_base_20250630_v1.0.0`) | `Apache-2.0` (`2025-06-30`) | `10` seeds (`101–110`) $\times$ `3` samples, `10` recycles, `200` steps ($\eta=1.50, \gamma_0=0.80$), `29HN` polymer template; automatic `+5..10` guided seeds (`ChiralAtom`, `VinaSteric`, `StereoBond`, `PlanarImproper` TFG) whenever Stage-1 gate rejection $\ge 20\%$ | `400` ligands |
| **Pool 2: Diverse Noise Schedule** | `Protenix v1.0.0` (`protenix_base_default_v1.0.0`) | `Apache-2.0` (`2021-09-30`) | `8` seeds (`201–208`) $\times$ `3` samples, `12` recycles, `250` steps ($\eta=1.25, \gamma_0=1.00$) on fragments $<20$ heavy atoms and multi-basin pockets | `225` ligands |
| **Pool 3: Template-Free Induced Fit** | `Protenix v1.0.0` (`protenix_base_20250630_v1.0.0`) | `Apache-2.0` (`2025-06-30`) | `5` seeds (`101–105`) $\times$ `5` samples, `--use_template false` to permit unconstrained `NS2B` $\beta$-hairpin and `B:Tyr161` conformational adaptation | `400` ligands |
| **Pool 4: Cross-Architecture Baseline** | `OpenFold3 v0.5.1` (`of3-ob-2025-06-30-174k.pt`) | `Apache-2.0` (`2025-06-30`) | `1–4` seeds $\times$ `5` diffusion samples, template-free (`1,704` four-layer-valid poses across `400 / 400` compounds) | `400` ligands |
| **Pool 5: Closed-State Holo Receptor Conditioning** | `Protenix v1.0.0` (`protenix_base_20250630_v1.0.0 --use_template true`) | `Apache-2.0` (`2025-06-30`) | `3` seeds (`301–303`) $\times$ `5` samples (+ fast-TFG chiral seeds `304–305`), conditioned on **4-slot closed-state Zika holo receptor mmCIFs with 100% of ligand, water, and ion atoms removed** (`153` curated 2-chain NS2B–NS3 donors; `135` strictly $\le$ `2025-06-30`) | `12` Unseen-12 + `22` priority unlocked targets |
| **Pool 6: 3rd-Architecture Arbitration** | `Boltz-2 v2.2.1` (`boltz2_conf.ckpt`) | `MIT` (`2023-06-01`) | `3` seeds (`501–503`) $\times$ `5` samples, `10` recycles, `200` steps (1.50), `29HN` polymer template | `29` high-disagreement targets |

*(Non-permissive checkpoints such as `protenix-v2` were excluded.)*

---

## 3. Physical Validity Gating & Unified `A3_holo_3family` Selection

### 3.1 Four-Layer Physical and Stereochemical Gate (`200 / 200` Live `PoseBusters`)
Unfiltered Rank-1 co-folding predictions exhibit `10–19%` tetrahedral chirality inversions and occasional steric clashes. Every candidate `.cif` is normalized to the official `A/B/C` PDB schema and must pass four sequential checks prior to pose selection:
1. **Construct & Chemical Graph Verification:** Official `OpenBind-Challenge-1-Tutorial` (`check_complex`) target sequence and RDKit bond-order isomorphism check.
2. **3D Coordinate Stereochemistry Check:** RDKit `AssignStereochemistryFrom3D` verification of exact $(R)/(S)$ tetrahedral centers and $(E)/(Z)$ double-bond geometry against input SMILES.
3. **InChI Equivalence Check:** 6-key `PoseBusters` InChI formula, connectivity, and stereochemical layer verification.
4. **Full 22-Check `PoseBusters v0.6.5` & Orthosteric Seating Gate:** Verification of bond lengths, bond angles, ring planarity, internal conformer energy, intermolecular steric distances, volume overlap, and ligand centroid distance to catalytic `B:Ser135 OG` $d_{\text{cat}} \le 11.83\text{ Å}$ (final `Update-09` range across 400 complexes: **`4.02 Å – 7.71 Å`**).

### 3.2 Unified Non-Circular `A3_holo_3family` Arbitration Protocol
Valid candidate poses for each compound are superposed into a common active-site coordinate frame via Kabsch alignment on `29HN` pocket $C\alpha$ atoms prior to symmetry-corrected heavy-atom RMSD evaluation:

* **Tier-1 Zero-Regression Lock (`393 / 400` compounds unchanged vs. `Update-08`):** Retain the baseline consensus pose byte-identically whenever it already aligns ($\le 1.35\text{ Å}$) to a high-occupancy ($\ge 0.80$) congeneric X-ray core or belongs to the pre-registered Tier-1 cross-confirmed lock cohort.
* **Rule `R1a` — Passive High-Occupancy ($\ge 0.80$) Crystal-Core Arbitration:** When a refined public Zika X-ray donor shares a congeneric scaffold ($\text{mean\occupancy} \ge 0.80$ and $\text{Tanimoto} \ge 0.30$ or $\text{MCS} \ge 13$ heavy atoms) and the baseline pose is displaced ($d_{\text{core}} \ge 1.45\text{ Å}$), select an **unrestrained co-folded candidate** achieving $d_{\text{core}} \le 1.25\text{ Å}$ ($\Delta d_{\text{core}} \ge 0.50\text{ Å}$) supported either by $\ge 2$ model pools (`137`, `350`, `354`) or by a high-coverage ($\ge 85\%$) holo-conditioned binding mode (`050`, where `7IAH_A1B84` covers `16/17` heavy atoms and reduces $d_{\text{core}}$ from `6.69 Å` to **`0.38 Å`**).
* **Rule `R1b` — Holo Cross-Conditioned Local In-Pocket Reorientation (`1.50 Å <= shift <= 3.20 Å`):** On apo `29HN`, local side-chain orientations can bias `apo-Protenix` and `OpenFold3` toward a locally flipped ring or amide rotamer while still sampling the holo orientation as a minority mode ($\ge 20\%$). When conditioning on ligand-stripped holo receptor templates shifts the majority cluster (`holo_self >= 0.55`, exceeding baseline holo support by $\ge +0.15$) within `1.50–3.20 Å` (excluding macro sub-pocket jumps), select the holo cluster medoid (`7IAW_WQY` on `Unseen-12`; `public_7I9Q_A1B9L` on `OST-64`; `244` and `245` vs. `7I9J_A1B89` on the challenge set).
* **Rule `R2` — Three-Architecture Consensus (`Protenix` + `OpenFold3` + `Boltz-2`):** For scaffolds lacking a crystal analogue where the baseline pose lacks multi-family consensus, update the selection only when **all three independent neural architectures** agree within $\le 1.30\text{ Å}$ (`blind_challenge_111`: `14/15` `Boltz-2` + `27/229` `Protenix` + `1/5` `OpenFold3`).

---

## 4. Quantitative Validation: Pinned Official `OST` Container & Live Leaderboard

### 4.1 Pinned Official `OpenStructure` (`OST_VERSION=2.12.0`) Benchmarks
All retrospective and temporal holdout evaluations were executed inside the pinned official evaluation container (`sha256:12af0d178f6909be94d82e46911fb6c2c6f133a0c49286758def59e3f2bea382`; joint success criteria: `BiSyRMSD < 1.50 Å`, `lDDT-PLI > 0.80`, and `PoseBusters` pass):
1. **`OST-64` (`n = 64` public Zika NS2B–NS3 complexes):** Evaluated under strict **leave-one-PDB-out and leave-one-InChIKey-block-out** exclusions across all receptor templates and crystal donors.
2. **`Unseen-12` (`n = 12` strictly post-`2025-06-30` Zika NS2B–NS3 complexes):** Crystal structures released after the `2025-06-30` training cutoff of all three models (`9RM4`, `9RM6`, `9RM7`, `9RGF`, `9RGG`, `7IAW`, `7IB1`, `7IB7`, `9QS2`, `9QSP`, `9IBY`, `9TPG`), predicted starting from apo `29HN` using **strictly pre-`2025-06-30` templates and crystal donors**. *(Five post-cutoff RCSB references are single-chain NS3 or multi-ligand depositions evaluated via `scoring_diagnostics.py` compatible subset chain mapping; continuous means are reported across all `12 / 12` subset-mapped complexes alongside strict `7 / 12` 2-chain counts.)*

| Benchmark Panel | Pipeline Variant | Official Strict (`<1.5 Å` & `PLI >0.8`) | Official Subset (`<1.5 Å` / `<2.0 Å`) | Official `PoseBusters` | Mean `BiSyRMSD` | Mean `lDDT-PLI` | Paired $\Delta$ vs. `Update-08` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OST-64`** *(Strict LOO)* | `Update-08` (`A1`) | `41 / 64` (`64.1%`) | `47 / 64` / `48 / 64` | `63 / 64` | `1.3542 Å` | `0.9028` | Baseline |
| **`OST-64`** *(Strict LOO)* | **`Update-09` (`A3`)** | **`42 / 64` (`65.6%`)** | **`48 / 64` / `49 / 64`** | **`64 / 64` (`100%`)** | **`1.2416 Å`** | **`0.9176`** | **`+1` Strict / `+2` `<2Å` Wins, `0` Losses** |
| **`Unseen-12`** *(Post-Cutoff)* | `OpenFold3` (`O0`) | `2 / 12` | `2 / 12` / `2 / 12` | `11 / 12` | `6.8741 Å` *(12)* | `0.4220` *(12)* | `-2` vs. `U08` |
| **`Unseen-12`** *(Post-Cutoff)* | `Update-05` (`A0` Apo-Ptx) | `2 / 12` | `3 / 12` / `3 / 12` | `11 / 12` | `6.3292 Å` *(12)* | `0.4491` *(12)* | `-1` vs. `U08` |
| **`Unseen-12`** *(Post-Cutoff)* | `Update-08` (`A1_precutoff`) | `3 / 12` | `4 / 12` / `4 / 12` | `12 / 12` (`100%`) | `5.8803 Å` *(12)* | `0.4905` *(12)* | Baseline (`9RM4` rescued: `1.07 Å`) |
| **`Unseen-12`** *(Post-Cutoff)* | `A3` *(2-Model R2 Ablation)* | `3 / 12` | `4 / 12` / `4 / 12` | `12 / 12` (`100%`) | `6.2156 Å` *(12)* | `0.4664` *(12)* | `+1` (`7IAW`) / `-1` (`7IB1`) $\to$ `0` net |
| **`Unseen-12`** *(Post-Cutoff)* | **`Update-09` (`A3_pre`, 3-Arch R2)** | **`3 / 12`** | **`5 / 12` / `5 / 12`** | **`12 / 12` (`100%`)** | **`5.8267 Å`** *(12)* | **`0.5017`** *(12)* | **`+1` Win (`7IAW`: `2.12 → 1.47 Å`), `0` Losses** |

*(Statistical note: At `n = 12` and `n = 64`, `+1` to `+2` paired differences serve primarily as non-regression quality gates rather than high-powered statistical significance tests.)*

### 4.2 Controlled Live Public-200 Leaderboard Progression (`silicocure.com`)

Official live scores evaluated on the [OpenBind Blind Challenge 1 Portal](https://huggingface.co/spaces/openadmet/openbind-blind-challenge-1):

| Live Submission | Date (UTC) | Archive `SHA-256` (Prefix) | Joint Successes | `PoseBusters` | `lDDT-PLI` Mean | `BiSyRMSD` Mean | Hypothesis Tested & Outcome |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Update-05`** | `2026-12-13` | `de741c8efe8a...` | `145 / 200` (`72.5%`) | `200 / 200` | `0.8501` | `1.5713 Å` | 4-pool `Protenix v1` + `OpenFold3` super-ensemble consensus |
| **`Update-06`** | `2026-12-14` | `843fc560adfa...` | `143 / 200` (`71.5%`) | `200 / 200` | `0.8487` | `1.5794 Å` | *Negative result:* Rigid-core `ETKDGv3/MMFF94s` coordinate tethering (`-2` losses; retracted) |
| **`Update-08`** | `2026-12-15` | `c857d22dc1ef...` | **`146 / 200` (`73.0%`)** | `200 / 200` | `0.8499` | **`1.5651 Å`** | *Passive* X-ray $d_{\text{core}}$ arbitration over raw co-folded poses (`5` swaps vs. `U05`, `+1` net win) |
| **`Update-09`** *(Final)* | `2026-12-16` | `dfbd00edc0ae...` | **`146 / 200` (`73.0%`)** | **`200 / 200`** | **`0.8500`** | `1.5671 Å` | Closed-state Holo-`Protenix` + high-occ ($\ge 0.80$) crystal + 3-arch consensus (`7` swaps vs. `U08` totaling `21.64 Å` coordinate shift, while public `200`-ligand `BiSyRMSD` sum changed by `+0.40 Å` with `0` pass/fail changes — consistent with most updated compounds residing in the held-out `200`-ligand final evaluation split or minor offsetting continuous RMSD shifts) |

---

## 5. Methodological Lessons, Implementation Scope, and Limitations

In line with the challenge goal of clarifying where current workflows succeed and where they fall short, four empirical observations stood out across our controlled ablations:

1. **Rigid-Core Force-Field Tethering vs. Full Flexible-Receptor Simulation (`Update-06`):**  
   In `Update-06`, tethering shared MCS core atoms onto analogue crystal coordinates and relaxing peripheral substituents with `ETKDGv3 + MMFF94s` against a static receptor wall reduced live performance by `-2` complexes (`145/200` $\to$ `143/200`). Importantly, **this outcome reflects the limitations of our static-receptor, rigid-core tethering approximation rather than physics-based simulation or Molecular Dynamics in general.** Within our compute budget, we did not execute explicit-solvent Molecular Dynamics (`OpenMM` / `OpenFF` / `AMBER` with flexible protein side chains, curated protonation/tautomer states, and crystallographic water networks) or alchemical free-energy (FEP) refinement. Because substituent additions frequently induce `0.6–1.2 Å` scaffold adjustments inside the binding site, pinning the core in implicit/gas-phase `MMFF94s` over-constrained the ligand, whereas full flexible-receptor explicit-solvent MD/FEP is specifically suited to model coupled protein–ligand–water relaxation. Within a co-folding workflow, using refined X-ray cores as a *passive* selection criterion among unrestrained co-folded poses (`Update-08` / `Update-09`) avoided artificial tether strain.
2. **Occupancy Stratification When Referencing `PanDDA` Fragment Structures:**  
   `PanDDA` event-map crystallography sensitively resolves low-occupancy (`0.20–0.35`) initial fragment binding events embedded in predominantly apo crystals. During early development, we observed that enforcing core-RMSD alignment against partial-occupancy fragment structures (`7HP5_A1BHA`, `occ = 0.32`; `7HP6_A1BG5`, `occ = 0.28`) could misguide larger elaborated analogues whose substituent growth shifts or reorients the binding mode. Restricting strict crystal-core arbitration to refined donors with mean ligand occupancy $\ge 0.80$ aligned our selector with fragment-to-lead structural biophysics.
3. **Scaffold Specificity in Maximum Common Substructure Matching (`7IAW_WQY`):**  
   Permissive small-ring MCS thresholds matched the post-cutoff 3-(aminomethyl)quinoline query `7IAW_WQY` (`NCc1cnc2ccccc2c1`) to a pre-cutoff isoquinoline donor (`7H28_A1AJ2`, `CNc1nccc2ccccc12`, `Tanimoto = 0.225`) at `0.30 Å` ring RMSD, misplacing the ring nitrogen and exocyclic `-CH2NH2` vector (`BiSyRMSD = 2.12 Å`, fail). Enforcing stricter congeneric thresholds ($\text{Tanimoto} \ge 0.30$ or $\text{MCS} \ge 13$ heavy atoms) eliminated cross-isomer false matches and allowed ligand-stripped holo-template `Protenix` (`Rule R1b`) to recover the experimental orientation (`BiSyRMSD = 1.47 Å`, `lDDT-PLI = 0.843`, pass).
4. **Correlated Two-Model Failure Modes (`7IB1_A1CDT`) and Remaining Post-Cutoff Challenges:**  
   On post-cutoff `7IB1_A1CDT`, `Holo-Protenix` and `OpenFold3` converged within `0.41 Å` on a non-native sub-pocket (`5.80 Å`) while `apo-Protenix` recovered the experimental binding mode (`1.14 Å`, pass), motivating our three-architecture (`Protenix` + `OpenFold3` + `Boltz-2`) requirement for non-crystallographic `Rule R2` updates. Notably, **`7 / 12` (`58%`) strictly post-cutoff `Unseen-12` complexes remained unsolved across all tested co-folding pools**, indicating substantial room for improvement through explicit-water modeling, rigorous MD/FEP physics rescoring, and enhanced conformational sampling on novel chemotypes.

---

## 6. Compute Footprint & Software Stack

* **Compute Infrastructure:** Executed on AWS EC2 single-GPU instances (`g7e.2xlarge` NVIDIA RTX PRO 6000 Blackwell and `g7.2xlarge` NVIDIA RTX PRO 4500 Blackwell in `eu-central-1`, bounded by automated UTC wall-clock shutdown guards; Phase-3 holo-template inference and official `OST` container verification completed in `29.03 min` at `\$1.33` compute cost) paired with local 8-core Apple Silicon (`M5`) multiprocessing for `Gemmi`, `RDKit`, and `PoseBusters` validation.
* **Open-Source Software & Licenses:** `Protenix v1.0.0` (`Apache-2.0`), `OpenFold3 v0.5.1 / OpenBind-0` (`Apache-2.0`), `Boltz-2 v2.2.1` (`MIT`), `OpenStructure v2.12.0` (`LGPL/Apache`), `PoseBusters v0.6.5` (`BSD-3-Clause`), `RDKit 2025/2026` (`BSD-3-Clause`), `Gemmi v0.7.5` (`MPL-2.0`).

---

<img width="1447" height="711" alt="image" src="https://github.com/user-attachments/assets/7915761c-ddd0-48cc-809c-9d66d130eafc" />

*picture 2: for sample analysis: CΑ-SUPERPOSED 3-MODEL LIGAND & POCKET OVERLAY - 9QS2 × 9QS2_A1I9X*

---

<img width="731" height="491" alt="image" src="https://github.com/user-attachments/assets/33b3db2d-2b3e-49f3-9f64-6ff0801a647d" />

*picture 3: sample analysis: 3D CO-FOLDED COMPLEX / blind_challenge_090 / OpenFold3 · Apache-2.0 / C16H20FN5O3 · 1649 atoms*

---

## Movie for Top-Management and Investors

https://github.com/user-attachments/assets/5803d1d6-6f5e-414e-9cb7-8c297446e812


