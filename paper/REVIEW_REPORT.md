# Red-Team Adversarial Peer Review Report — DistFuse arXiv v1

- **Reviewer role:** `reviewer-redteam` (Task 5.4, strict AALTD / ECML PKDD / DAMI / JMLR standards)
- **Audited commit / tag:** `v0.4.1-paper-freeze` (`c384a42`)
- **Audited artifact:** `paper/main.pdf` (clean rebuild via `env -i HOME="$HOME" PATH="/usr/bin:/bin" make -C paper clean && make -C paper check`)
- **Ground-truth registry:** `paper/data/master_results.json` (`mode="complete_12_of_12"`, `13,466 / 13,608` ok, `142` timeouts $\le 7{,}200\,\text{s}$, `0` errors)
- **Overall Recommendation (Pre-Fix):** **Major Revision Required before arXiv v1 upload.** The underlying experimental campaign, anti-leakage `holdout3` verification, and honesty about failure boundaries are unusually strong; however, there are **6 Critical blockers** (including Tables 3–9 floating after the References onto pp. 36–40, 4 factual formula/rule errors inside Figure 1, swapped `L`/`R` rule descriptions in Table 8 and Section 7.2, severe page-edge clipping up to `111.36 pt`, a hallucinated `837` BDG2 building count in the Introduction, and an incomplete 3-sentence placeholder abstract with zero quantitative results) that must be fixed before release.

---

## 1. Build & Visual Audit Summary

| Check | Result | Details |
| :--- | :---: | :--- |
| Clean `pdflatex` + `bibtex` build (`make -C paper clean && make -C paper check`) | **PASS (exit 0)** | 0 LaTeX errors, 0 undefined references, 0 undefined citations, 0 BibTeX warnings (`40/40` BibTeX entries cited, `0` unused, `0` missing). |
| Total PDF page count | **46 pages** | **Main text:** pp. 1–31 (31 pp.) · **References:** pp. 32–35 (4 pp.) · **Dumped main-body floats (BUG!):** pp. 36–40 (5 pp., Tables 3–9 after References!) · **Appendix (A–D):** pp. 41–46 (6 pp.). |
| LaTeX / Package warnings (`build/main.log`) | **5 warnings** | 3$\times$ `LaTeX Font Warning: Font shape T1/cmr/m/scit undefined` (`04_method.tex:216,222`); 2$\times$ `Package hyperref Warning: Token not allowed in a PDF string` (`05_protocol.tex:34`). |
| `Overfull \hbox` count (`build/main.log`) | **20 boxes** | Range **`0.68 pt` to `111.36 pt`**; **14 boxes $> 10\text{ pt}$**; **2 boxes visually clip text/columns right off the page edge** (`05_protocol.tex:37` at `111.36 pt` and `09_appendix.tex:233–253` Table 15 at `87.70 pt`). |
| `Underfull \hbox` count (`build/main.log`) | **14 boxes** | Mostly narrow `X`-column cells in `09_appendix.tex:142` (`tab:app-hparams`, badness 10000) plus 2 captions (`fig2` badness 6608, `tab9` badness 10000). |
| Visual inspection (`pdftoppm -png -r 140`, 10 key pages inspected) | **FAIL** | Caught: (1) Tables 3–9 piled up after References on pp. 36–40; (2) 4 factual errors inside Figure 1 (`fig1_pipeline.pdf`); (3) clipped text off right edge on p. 17 (`05_protocol.tex:37`) and p. 45 (`tab:app-tsml`); (4) minor bar-label overlaps and legend subscript clipping in Figure 4 (`fig6_holdout3.pdf`, p. 23). |

### Complete Inventory of All 20 `Overfull \hbox` Warnings (`paper/build/main.log`)

| # | Overflow | File & Lines | Offending Content / Cause |
| :-: | --: | :--- | :--- |
| 1 | **111.36 pt** | `sections/05_protocol.tex:37–38` | `catch22+PLSCAN/HDBSCAN` — **visually clipped off right page edge (p. 17)** |
| 2 | **87.70 pt** | `sections/09_appendix.tex:233–253` | `tab:app-tsml` missing `\resizebox{\linewidth}{!}` — **rightmost column clipped off p. 45** |
| 3 | **82.86 pt** | `sections/05_protocol.tex:10–11` | `\texttt{SelfRegulationSCP1/2}`, `\texttt{FiftyWords/WordSynonyms}` unbreakable `\texttt` |
| 4 | **66.43 pt** | `sections/09_appendix.tex:3–4` | `\texttt{Cricket*}`, `\texttt{NonInvasiveFetalECGThorax1/2}` unbreakable `\texttt` |
| 5 | **61.52 pt** | `sections/09_appendix.tex:146–147` | `\texttt{6.14.0-37-generic}` / `\texttt{benchmarks/env\_versions.txt}` unbreakable `\texttt` |
| 6 | **47.36 pt** | `sections/04_method.tex:91–97` | `\texttt{persistence\_measure="distance"}` unbreakable inline code |
| 7 | **43.49 pt** | `sections/05_protocol.tex:10–11` | `\texttt{UWaveGestureLibrary*}`, `\texttt{GunPoint*}` unbreakable `\texttt` |
| 8 | **40.86 pt** | `sections/09_appendix.tex:3–4` | `\texttt{EOGHorizontal/VerticalSignal}`, `\texttt{SelfRegulationSCP1/2}` |
| 9 | **35.46 pt** | `sections/08_limitations_conclusion.tex:43–44` | Inline formula `$\minms = \max(3, \min(10, \lfloor \log_2 \max(8, N) \rceil))$` |
| 10 | **29.14 pt** | `sections/09_appendix.tex:146–147` | `\texttt{tslearn==0.10.0}` / `\texttt{fast-plscan==0.2.1}` |
| 11 | **28.09 pt** | `sections/09_appendix.tex:261–262` | `\texttt{paper/data/master\_results.json}` |
| 12 | **27.16 pt** | `sections/04_method.tex:22–23` | `\texttt{preprocess="log"}` in `\paragraph` lead line |
| 13 | **12.09 pt** | `sections/03_problem_and_metrics.tex:61–64` | Inline equation `$P_{\mathrm{pair}} = ...$` / `$R_{\mathrm{pair}} = ...$` |
| 14 | **11.21 pt** | `sections/09_appendix.tex:300` (logged L309) | `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1` inside `verbatim` |
| 15 | 8.31 pt | `sections/09_appendix.tex:5–6` | `50,000, D=200` / `SYNTH_DEV_SEEDS` |
| 16 | 5.71 pt | `sections/05_protocol.tex:26–27` | `$f \in \{0.0, 0.15, 0.30, 0.50\}$` |
| 17 | 4.59 pt | `sections/09_appendix.tex:5–6` | `\texttt{aeon==1.6.0}` / `\texttt{paper/data/master\_results.json}` |
| 18 | 3.18 pt | `sections/09_appendix.tex:151–152` | `\freezetag` |
| 19 | 1.25 pt | `sections/09_appendix.tex:3–4` | `\texttt{EthanolConcentration/Level}` |
| 20 | 0.68 pt | `sections/08_limitations_conclusion.tex:23–24` | `2.1%--5.7%` |

---

## 2. Programmatic Number Spot-Check Table (48 Verified Rows)

All 48 checks were run programmatically in Python directly against `paper/data/master_results.json`. **Result: `44 / 48 PASS`, `4 / 48 FAIL`** (zero false positives).

| # | Paper Location | Quantity Checked | Paper Claim | Ground Truth (`master_results.json`) | Status |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 1 | `01_intro:29`, `05_prot:3`, App Tab 16 | Global ok / total / timeout / error | `13,466 / 13,608 / 142 / 0` | `13,466 / 13,608 / 142 / 0` | **PASS** |
| 2 | `06_results:9`, Tab 1 | Synth v0.4.1 All Clean ARI median | `0.990` | `0.989673` | **PASS** |
| 3 | `06_results:9`, Tab 1 | Synth v0.4.1 All +16.7% OOD $\arial$ ($n=120$) | `0.948` | `0.947686` | **PASS** |
| 4 | `06_results:9`, Tab 1 | Synth v0.4.1 HIST-1D Clean $\aristr$ | `0.982` | `0.982288` | **PASS** |
| 5 | `06_results:17`, Tab 2 | UEA Clean \knnleiden\ Core-14 $\aristr$ | `0.482` | `0.482458` | **PASS** |
| 6 | `06_results:19`, Tab 2 | UEA Clean \distlag(dist) rank ($N=17$) | `3.76` | `3.7647` (`size` = `3.6176`) | **PASS** |
| 7 | `06_results:19`, Tab 2 | UEA Clean \distlag(dist) rank ($N=7$) | `3.64` | `3.6429` | **PASS** |
| 8 | `01_intro:41`, `06_res:36`, Tab 3 | UEA $+30\%$ IAAFT \distlag\ $\arial$ / $\fstar$ | `0.304` / `0.405` | `0.3038` / `0.4051` | **PASS** |
| 9 | `01_intro:41`, `06_res:38`, Tab 3 | UEA $+30\%$ Singletons \distlag\ $\arial$ / $\fstar$ | `0.408` / `0.450` | `0.4085` / `0.4503` | **PASS** |
| 10 | `06_res:39`, `08_lim:13`, Tab 3 | UEA $+30\%$ OOD \distlag\ $\bgleak$ | `0.9071` | `0.90706` | **PASS** |
| 11 | `01_intro:41`, `06_res:37`, Tab 3 | UEA $+50\%$ IAAFT \distlag\ vs \knnleiden\ $\arial$ | `0.319` / `0.169` | `0.3192` / `0.1691` | **PASS** |
| 12 | **`08_lim:15`** vs `01_intro:41` / Tab 3 | UEA $+30\%$ IAAFT avg rank | **`2.64`** (unlabelled!) | `2.29` (7m zero-TO) / `2.43` (9m int.); `2.64` is 9m timeout-penalized | **FAIL** |
| 13 | **`08_lim:15`** vs `01_intro:41` / Tab 3 | UEA $+30\%$ Singletons avg rank | **`2.86`** (unlabelled!) | `2.50` (7m zero-TO) / `2.29` (9m int.); `2.86` is 9m timeout-penalized | **FAIL** |
| 14 | `06_res:46`, Tab 4, App Tab 15 | `tsml-eval` KASBA / k-Shape / k-means Pearson $r$ | `0.953` / `0.978` / `0.989` | `0.9528` / `0.9778` / `0.9890` | **PASS** |
| 15 | `06_res:50`, Tab 4 | UCR Clean unk-$k$ \distlag(dist) inter. rank | `2.67` | `2.6667` | **PASS** |
| 16 | `06_res:51`, Tab 4 | UCR $+30\%$ IAAFT \distlag(LR) inter. rank | `2.30` | `2.3043` | **PASS** |
| 17 | `08_lim:18` | UCR Spearman $\rho$ (margin vs $N$) OOD / IAAFT | `-0.4505` / `-0.3452` | `-0.4505` / `-0.3452` | **PASS** |
| 18 | **`01_intro:44`** vs `05_prot:21` / Tab 5 | BDG2 host buildings count in mixing test | **`837`** | **`1,256`** (`n_sig=1256`, `n_bg=251`) | **FAIL** |
| 19 | `06_res:59`, `08_lim:8`, Tab 5 | S\&P 500 Daily mkt-rem \distlag-Sp $\aristr$ | `0.5298` | `0.529829` | **PASS** |
| 20 | `06_res:63`, `08_lim:15`, Tab 5 | BDG2+S\&P 500 \distlag\ $\arial$ / $\bgleak$ / mixed | `0.0470` / `0.7729` / `0` | `0.0470` / `0.7729` / `0` | **PASS** |
| 21 | `01_intro:33`, `04_meth:256` | High-$D$ synth $D=1$ & $D=32$ Stage-1 BG absorption | `0.175` / `1.000` | `0.175` / `1.000` | **PASS** |
| 22 | `04_meth:256` | High-$D$ synth $D=32$ $\sigma_{\text{fused}}/\sigma_1$ | `0.680` | `0.679736` | **PASS** |
| 23 | `04_meth:256` | High-$D$ synth $D=8$ unscaled L-recall vs $\prod p_c$ | `0.175` / `0.152` | `0.175` / `0.152` | **PASS** |
| 24 | `04_meth:260`, `08_lim:21` | High-$D$ real \distlabel\ cov / abstain / $\arial$ | `0.309` / `0.502` / `0.042` | `0.3090` / `0.5021` / `0.0424` | **PASS** |
| 25 | `04_meth:261` | High-$D$ real pure-BG rate (SNF/Scatt/c22/DistLag) | `0.649`/`0.292`/`0.197`/`0.502` | `0.649`/`0.292`/`0.197`/`0.502` | **PASS** |
| 26 | `07_abl:11`, Tab 7 | Dev $N=190$ PLSCAN(dist)+`min_ms` med / mean | `0.949` / `0.705` | `0.949` / `0.705` (`native_tier1`) | **PASS** |
| 27 | `07_abl:11`, Tab 7 | Dev selector speedup A5m / PLSCAN(dist) | `7.9x` | `7.886x` (`3.61 / 0.46`) | **PASS** |
| 28 | `07_abl:11`, Tab 7 | Dev $D \ge 2$ BG dist vs size Wilcoxon $p$ | `0.0014` | `0.001447` | **PASS** |
| 29 | `07_abl:36` | $\aurc_{\text{norm}}$ \distlag\ Synth / UEA | `0.0004` / `0.2257` | `0.0004` / `0.2257` | **PASS** |
| 30 | `03_prob:29`, `07_abl:38` | UEA+OOD 3-valued vs force-assign $\text{ARI}_{\text{sig,asgn}}$ | `0.789` / `0.677` | `0.789` / `0.677` | **PASS** |
| 31 | `07_abl:51` | Imbalance $20{:}1$ \distlag(dist) Minority $\text{F}_1$ / $\arial$ | `0.987` / `0.993` | `0.987` / `0.993` | **PASS** |
| 32 | `07_abl:52` | Non-cyclic shift $J=20$ (+BG) auto vs zero-lag | `0.813` / `0.666` | `0.813` / `0.666` | **PASS** |
| 33 | `01_intro:42`, `07_abl:60`, Tab 9 | Scaling $N=20\text{k}$ wall time & $N$-exponent | `612.0 s` / `1.36` | `611.97 s` / `1.358` | **PASS** |
| 34 | `07_abl:64`, Tab 9 | Approx ECDF $N=10\text{k}$ RAM saved & ARI(Ex,Ap) | `1,297.7 MB` / `0.9990` | `1,297.65 MB` / `0.9990` | **PASS** |
| 35 | **`08_lim:26`** vs `07_abl:64` / Tab 9 | $N=20\text{k}$ Peak RAM unit conversion | **`6.58 GiB`** | `6,577.4 MB` = **`6.42 GiB`** (or `6.58 GB` decimal) | **FAIL** |
| 36 | `01_intro:42`, `06_res:78`, Tab 6 | Holdout3 Synth \distlag(dist) avg rank | `3.36` | `3.3576` | **PASS** |
| 37 | `01_intro:34`, `06_res:79`, Tab 6 | Holdout3 `min_ms` $D \ge 8$ $\bgfone$ & W/T/L | `0.105` $\to$ `0.710` (`20/0/0`) | `0.1054` $\to$ `0.7097` (`20/0/0`) | **PASS** |
| 38 | `04_meth:258`, `06_res:79`, Tab 6 | Holdout3 `min_ms` $D \ge 2$ $\bgfone$ & W/T/L | `0.667` $\to$ `0.904` (`74/1/0`) | `0.6667` $\to$ `0.9041` (`74/1/0`) | **PASS** |
| 39 | `01_intro:42`, `06_res:80`, Tab 6 | Holdout3 UEA $+30\%$ BG \distlag\ rank (All / Int) | `3.58` / `3.67` | `3.58` / `3.67` | **PASS** |
| 40 | `01_intro:46`, `06_res:82`, Tab 6 | Holdout3 UCR $+30\%$ BG \distlag\ vs DISCO (All) | `5.14` / `3.72` | `5.1389` / `3.7222` | **PASS** |
| 41 | `01_intro:42`, `06_res:81`, Tab 6 | Holdout3 Combined 12 Real \distlag\ rank (All / Int) | `3.90` / `4.20` | `3.90` / `4.20` | **PASS** |
| 42 | `01_intro:42`, `06_res:80`, `08_lim:48` | Holdout3 UEA scale stress $\max|\Delta|$ DistLag / KASBA | `0.0089` / `0.7965` | `0.0089` / `0.7965` | **PASS** |
| 43 | `08_lim:18` | Holdout3 UCR Clean \distlag(dist) rank | `3.33` | `3.3333` | **PASS** |
| 44 | `09_app:250`, App Tab 15 | Anchor `GunPoint` KASBA ours / `tsml` / DistLag | `-0.0049` / `-0.0049` / `0.2163` | `-0.0049` / `-0.0049` / `0.2163` | **PASS** |
| 45 | `08_lim:47` | Holdout3 `min_ms` $D \ge 8$ coverage median | `100%` (`1.000`) | `1.000` | **PASS** |
| 46 | `04_meth:207` | High-$D$ synth empirical $\mu_{\mathrm{bg}}$ vs $\mu_{\mathrm{bs}}$ (mean across $D$) | `0.445` / `0.579` | `0.446` / `0.579` | **PASS** |
| 47 | `04_meth:257` | High-$D$ synth $D=8$ `min_ms` $\bgfone$ & $\arial$ | `0.298`/`0.788`, `0.822`/`0.967` | `0.298`/`0.788`, `0.822`/`0.967` | **PASS** |
| 48 | `09_app:173`, App Tab 13 | Holdout3 `ERing` Clean $\aristr$ | `0.9761` | `0.976088` | **PASS** |

---

## 3. Critical Issues (Must Fix Before arXiv v1)

### [C1] Float Pileup: Tables 3–9 Are Dumped *After* the References (Pages 36–40)
- **Owners:** `build_figures.py` (table float specifiers) + `main.tex` (float parameters / `\FloatBarrier`)
- **Evidence:** In `paper/main.pdf`, **References** appear on pp. 32–35, followed by **Table 3** (p. 36), **Table 4** (p. 37), **Tables 5–6** (p. 38), **Tables 7–8** (p. 39), and **Table 9** (p. 40), before Appendix A begins on p. 41.
- **Root Cause:** Every auto-generated `paper/tables/tab_*.tex` uses `\begin{table}[t]` (excluding `p`, `h`, `b`). Tall tables (`tab_uea_bg`, `tab_ucr`, `tab_holdout3`) exceed LaTeX's default `\topfraction` (`0.70`), so LaTeX blocks the entire table float queue starting at `tab_uea_bg` until `\clearpage` before `\appendix` (`paper/main.tex:182`).
- **Exact Fix:**
  1. In `paper/scripts/build_figures.py`, emit `\begin{table}[htbp]` (or `[tbp]`) for all 9 generated `tab_*.tex` files.
  2. In `paper/main.tex` preamble, relax float fractions: `\renewcommand{\topfraction}{0.88}`, `\renewcommand{\bottomfraction}{0.80}`, `\renewcommand{\textfraction}{0.08}`, `\renewcommand{\floatpagefraction}{0.75}`.
  3. Add `\FloatBarrier` immediately before `\bibliographystyle{abbrvnat}` (`paper/main.tex:179`) so no main-text float can ever cross past the References.

### [C2] Four Factual Formula / Semantic Errors Inside Figure 1 (`fig1_pipeline.pdf`)
- **Owner:** `build_figures.py` (`paper/figures/fig1_pipeline.pdf`, rendered on p. 8)
- **Evidence (from visual inspection of p. 8 vs. `distfuse/distances/_kernels.py` & `distfuse/cluster/models.py`):**
  1. **Spearman box** prints `$1 - |\rho_{\text{rank}}|$` — **FALSE**: `_kernels.py:80` and `04_method.tex` Eq. (10) compute signed $(1 - \rho_{\text{rank}})/2 \in [0, 1]$ (anti-correlated series are maximally distant, NOT close!).
  2. **Scattering box** prints `Wavelet L_2 (shape)` — **FALSE**: `_kernels.py:185–196` and `04_method.tex:50` compute **cosine distance** ($1 - \langle z_i, z_j \rangle$) on z-normalized log-scattering embeddings, not Euclidean $L_2$.
  3. **Ordinal box** prints `JS div. (local motifs)` — **FALSE**: `_kernels.py:181–196` and `04_method.tex` Eq. (11) compute **cosine distance on $\sqrt{p}$** ($1 - \text{mean Bhattacharyya coeff.}$), not Jensen–Shannon divergence.
  4. **LR Background Rule box** prints `L: low density` / `R: unanimous noise` — **SWAPPED/FALSE**: `models.py:57–59`, `_background.py:66–68`, and `04_method.tex:121–122` define **`L`: unanimous per-channel noise $\to \labbg$ (`N1`)** and **`R`: Stage-1 fused noise not unanimously confirmed $\to \lababs$ (`N2`)**.
  5. **Figure footer** writes `min_ms = max(3, min(10, round(log2 N)))` — missing `max(8, N)` (`models.py:193`).
- **Exact Fix:** Update all five strings in `build_figures.py` and regenerate `fig1_pipeline.pdf`.

### [C3] Swapped `L`-Rule and `R`-Rule Definitions in Table 8 and Section 7.2
- **Owners:** `build_figures.py` (`paper/tables/tab_ablations.tex:37–38`) + `writer-experiments` (`paper/sections/07_ablations_and_scaling.tex:24`)
- **Evidence:**
  - `tab_ablations.tex:37–38`: `L-rule only (low density)` and `R-rule only (unanimous noise)`.
  - `07_ablations_and_scaling.tex:24`: *"The low-density `L`-rule drives most of the recall gain (`0.885` Synth / `0.046` UEA), while the unanimous-noise `R`-rule serves as an additional precision filter."*
  - Directly contradicts `distfuse/cluster/models.py:57–59`, `distfuse/cluster/_background.py:66–68`, and `04_method.tex:121–122` (`L` = unanimous per-channel noise override to `-1` [`N1`]; `R` = rescue unconfirmed Stage-1 fused noise from `-1` to `-2` [`N2`]).
- **Exact Fix:** Relabel Table 8 rows in `build_figures.py` to `L-rule only (unanimous noise → -1)` and `R-rule only (unconfirmed S1 → -2)`, and correct `07_ablations_and_scaling.tex:24` accordingly.

### [C4] Severe Page-Edge Text & Table Clipping (`111.36 pt` and `87.70 pt` Overfull `\hbox`es)
- **Owners:** `writer-experiments` (`05_protocol.tex`), `writer-disc-appendix` (`09_appendix.tex`, `08_limitations_conclusion.tex`), `writer-intro-method` (`03_problem_and_metrics.tex`, `04_method.tex`)
- **Evidence:**
  - `05_protocol.tex:37` (`111.36 pt` overfull): `catch22+PLSCAN/HDBSCAN` literally runs off the right edge of page 17.
  - `09_appendix.tex:233–253` (`87.70 pt` overfull): Table 15 (`tab:app-tsml`) lacks `\resizebox{\linewidth}{!}` so its rightmost column (`Med. tsml` / `DistLagFuse (unk-k)`) is clipped off page 45.
  - Additional $> 25\text{ pt}$ overflows in `05_protocol.tex:10` (`82.86 pt`, `43.49 pt`), `09_appendix.tex:3` (`66.43 pt`, `40.86 pt`), `09_appendix.tex:146` (`61.52 pt`, `29.14 pt`), `04_method.tex:91` (`47.36 pt`), `08_limitations_conclusion.tex:43` (`35.46 pt`), `09_appendix.tex:261` (`28.09 pt`), and `04_method.tex:22` (`27.16 pt`), plus `09_appendix.tex:300` (`11.21 pt` verbatim line).
- **Exact Fix:** Wrap `tab:app-tsml` in `\resizebox{\linewidth}{!}{...}`; break long `\texttt{...}` tokens with `\allowbreak` or `\path{...}` (from `xurl`, already loaded!) or allow spaces after slashes (`/` $\to$ `/\allowbreak{}`); split the long `export ...` verbatim command on `09_appendix.tex:300` across two lines with `\`; rephrase lines with long inline formulas (`03_problem_and_metrics.tex:61`, `08_limitations_conclusion.tex:43`). Target: **zero `Overfull \hbox` $> 2\text{ pt}$**.

### [C5] Incomplete Placeholder Abstract (Zero Quantitative Results or Scope Boundaries)
- **Owner:** `main.tex` (`paper/main.tex:166–168`)
- **Evidence:** The current abstract is only 3 sentences (~110 words) and omits: (a) the benchmark scale (`13,608` audited single-threaded runs across 12 studies, synthetic/UEA/UCR/real panels), (b) headline quantitative wins (UEA $+30\%$/$+50\%$ \iaaft\ & singletons rank #1, locked `holdout3` rank #1 on Synthetic, `UEA_HOLDOUT3`, and Combined 12 unseen real datasets, `min_ms` 20/0/0 rescue at $D \ge 8$, $N=20{,}000$ scaling), and (c) honest scope boundaries (coherent \ood\ donor blocks with $\bgleak = 0.907$, clean UEA lead by \knnleiden, and univariate $D=1$ `UCR_HOLDOUT3` where \disco+\texttt{LR} beats \plscan\ \texttt{distance}).
- **Exact Fix:** Expand the abstract in `main.tex:166–168` to ~180–230 words summarizing problem, mechanism, method, headline quantitative results (both Public and single-shot `holdout3`), and honest boundaries.

### [C6] Stale / Hallucinated BDG2 Host Building Count (`837` vs. `1,256`) in Introduction
- **Owner:** `writer-intro-method` (`paper/sections/01_intro.tex:44`)
- **Evidence:** `01_intro.tex:44` states: *"when injecting $251$ S\&P~500 stocks into **$837$** BDG2 buildings, \cref{tab:real-panels}"*. In `master_results.json` (`studies["real_panels"]`, `bdg2_stocks_injected_daily`), `n_sig = 1256` (`n_bg_actual = 251`), and `05_protocol.tex:21`, `06_results.tex:63`, and `tab_real_panels.tex:5,29` all correctly report **`1,256`** buildings.
- **Exact Fix:** Change `837` to `1{,}256` at `01_intro.tex:44`.

---

## 4. Major Issues (Should Fix)

### [M1] Unlabelled / Conflicting UEA-with-Background Ranks in Discussion (`2.64`/`2.86` vs. `2.29`/`2.50`)
- **Owner:** `writer-disc-appendix` (`paper/sections/08_limitations_conclusion.tex:15`)
- **Evidence:** `08_limitations_conclusion.tex:15` cites `rank 2.64` (`+30% IAAFT`) and `rank 2.86` (`+30% singletons`), which come from the 9-method all-dataset timeout-penalized table (`cd_bg30.*.ari_all`, not shown in Table 3), whereas `01_intro.tex:41`, `06_results.tex:36,38`, and Table 3 (`tab_uea_bg`) consistently report the 7-method zero-timeout ranks **`2.29`** and **`2.50`** (and 9-method intersection ranks `2.43` and `2.29`).
- **Exact Fix:** Sync `08_limitations_conclusion.tex:15` to Table 3's 7-method zero-timeout ranks (`2.29` and `2.50`, matching `01_intro.tex` and `06_results.tex`), or explicitly qualify the pool.

### [M2] Code-vs-Text Inaccuracies in Appendix Table 12, Section 8, and Table 9
- **Owners:** `writer-disc-appendix` (`09_appendix.tex:121,124,128`, `08_limitations_conclusion.tex:26`) + `build_figures.py` (`tab_scalability.tex:22`)
- **Evidence:**
  1. **`09_appendix.tex:124` (false Stage-1 null gate):** Claims Stage-1 \plscan\ falls back to `(30, 10)` *"if $<2$ clusters or null-rejected"*. Actual code (`distfuse/cluster/_stage1_auto.py:266`) checks `reliable = bool(k >= 2 and max_p > 0)` (zero persistence, NOT permutation-null; permutation-null is only used in `A5m` and Stage-2!). Matches `04_method.tex:95`, contradicts `09_appendix.tex:124`.
  2. **`09_appendix.tex:128` (wrong threshold variable & incomplete voting description):** Writes `B=9 for N <= 3,000` — actual code (`_stage2.py:157`) thresholds on **coarse group size $n_r \le 3{,}000$**, not panel size $N$ (and `04_method.tex:109` correctly uses $n_r$). Also writes `K_NEIGHBOURS=15` without noting that $k \in \{5, 10, 15, 25, 40\}$ is selected via 20% core holdout (`K_NEIGHBOURS=15` is only the `<25` cores fallback, `_stage2.py:226`).
  3. **`08_limitations_conclusion.tex:26`, `09_appendix.tex:121`, `tab_scalability.tex:22` ("histogram ECDF" misnomer):** All three call the $N > 10{,}000$ approximate ECDF a *"histogram ECDF"*. Actual code (`distfuse/distances/_ecdf.py:19–39`) and `04_method.tex:77` implement a **4M-pair sampled empirical knot ECDF with piecewise-linear `np.interp`** (NOT binned histograms). Unify terminology to *"sampled approximate ECDF"* across all files.
  4. **`08_limitations_conclusion.tex:26` (MB vs. GiB unit error):** Reports `6.58 GiB` peak RAM at $N=20{,}000$, whereas `master_results.json` and `tab_scalability.tex:20` report `6,577.4 MB` = **`6.42 GiB`** (binary) or **`6.58 GB`** (decimal). Fix to `6.42 GiB` (`6,577.4 MB`).

### [M3] LaTeX Font & Hyperref Warnings + False "zero warnings" Claim
- **Owners:** `main.tex` (macros), `writer-experiments` (`05_protocol.tex:34`), `writer-disc-appendix` (`09_appendix.tex:298`)
- **Evidence:**
  - `04_method.tex:216,222` triggers 3 `LaTeX Font Warning: Font shape T1/cmr/m/scit undefined` because `\distlag` / `\distlabel` (`\textsc{...}`) appear inside the italic `proposition` environment. Fix cleanly once in `main.tex:99–110` by wrapping `\textsc` macros with `\textnormal{\textsc{...}}` (or `\textup{\textsc{...}}`).
  - `05_protocol.tex:34` triggers 2 `Package hyperref Warning: Token not allowed in a PDF string` from `$k$` in `\subsection{Baselines, Symmetric $k$-Selection, and Resource Budget}`. Fix with `\texorpdfstring{$k$}{k}`.
  - `09_appendix.tex:298` claims *"compile `paper/main.pdf` with zero warnings"* — ensure all 5 warnings + overfull boxes are eliminated before keeping that claim.

### [M4] Theoretical Scope Qualifications (Propositions 4.1 & 4.2) and Baseline-Grid Discussion
- **Owners:** `writer-intro-method` (`04_method.tex:172–245`), `writer-experiments` (`05_protocol.tex:37`)
- **Evidence:**
  1. **Prop. 4.1 (`04_method.tex:172–209`):** The variance-contraction algebra is sound under its stated independence hypothesis, but a DAMI/JMLR referee will note two theoretical gaps: (a) ECDF-transformed distances $U^{(d)}_{ij}$ and $U^{(d)}_{ik}$ sharing a node $i$ are dependent across pairs (U-statistic structure), and (b) Eq. (15) proves a *mean-pair* standardized gap $\Theta(\sqrt{D})$ rather than a formal high-probability theorem on mutual-reachability MST edge order statistics (which scale with $\log N$). Add a short `Remark` after Prop. 4.1 explicitly framing it as a stylized pairwise-concentration model explaining the mechanism, whose finite-$N$ MST effect is confirmed empirically in Fig. 2 and Table 6.
  2. **Prop. 4.2 (`04_method.tex:212–229`):** Explicitly note in a brief sentence that when background is a *coherent* multi-channel OOD population (rather than independent per-channel noise), channel-level noise events are positively correlated with $p_d \approx 0$, which directly predicts the coherent-OOD boundary observed on UEA and BDG2+S\&P~500.
  3. **Baseline 8-point $k$-grid fairness (`05_protocol.tex:37`):** Explicitly acknowledge that constraining \kshape/\kasba\ to the 8-point grid $\{2,3,5,8,12,18,25,30\}$ can incur small quantization mismatch when true $K$ lies off-grid (e.g., $K \in \{4, 6, 7, 10, 14, 20, 26\}$), and note why the separate `oracle_k` ceiling tables (Tables 2, 4, 5) bound this effect.

### [M5] Related Work Gap: Contrast With "Three-Way Clustering" and Missing Seminal TS References
- **Owner:** `writer-intro-method` (`paper/sections/02_related_work.tex`, plus `paper/references.bib` if coordinator approves adding refs)
- **Evidence:**
  - The paper introduces **"three-valued time series panel clustering"** (`k >= 0`, `-1` background, `-2` abstain), yet `02_related_work.tex` never mentions **three-way clustering** (Yao's three-way decision theory / Yu et al., 2016) or **evidential/credal clustering** (Denoeux & Masson, 2004, ECM). A DAMI or JMLR reviewer will immediately ask how three-valued clustering differs from three-way clustering (where objects belong to *core*, *fringe/boundary*, or *outside* of specific clusters, vs. here where `-1` is a global *positive background claim* scored by `\bgfone` and `-2` is global *selective abstention* scored by `\aurc`). Adding 2–3 sentences contrasting these frameworks preempts a predictable reviewer critique.
  - Also consider briefly positioning **DTW Barycenter Averaging (DBA)** (Petitjean et al., 2011) and **ROCKET/MiniROCKET** (Dempster et al., 2020/2021) as canonical elastic-averaging and fast convolutional-feature baselines in Sections 2.1–2.2.

### [M6] Visual & Caption Clarity Issues in Figure 4 (`fig6_holdout3.pdf`, p. 23)
- **Owner:** `build_figures.py` (`fig6_holdout3.pdf`) + `writer-experiments` (`06_results.tex:72`)
- **Evidence (from visual inspection of p. 23):**
  1. In Panel (d), horizontal bar value annotations slightly collide/overlap between adjacent bars (`4.75/4.24/3.72`, `4.94/4.51/4.08`, `6.22/5.44/4.67`, `6.61/5.69/4.78`). Increase vertical bar spacing or use a slightly smaller font/offset.
  2. In Panel (b) legend, the subscript `2` in `log_2 N` slightly touches/clips the bottom legend box edge.
  3. Panel (d) plots `UEA (D>=2, 9m, 18 pairs)` with rank `2.67` for `DistLagFuse (dist+LR)`, whereas Table 6(b) reports `3.58` (12 methods). Explicitly clarify in the Figure 4 caption (`06_results.tex:72`) that Panel (d) restricts `UEA_HOLDOUT3` to the **9 methods shared with `UCR_HOLDOUT3`** so the three bars sit on a common 1–9 rank scale (whereas Table 6(b) ranks all 12 UEA methods).

---

## 5. Minor / Polish Issues

1. **Formula consistency for `\minms` (`writer-experiments` & `writer-disc-appendix`):**
   - `07_ablations_and_scaling.tex:13` writes `\operatorname{round}(\log_2 N)` (omitting `\max(8, N)`). Standardize across Sections 1, 4, 7, 8, and Appendix B to `\max(3, \min(10, \operatorname{round}(\log_2 \max(8, N))))` (and avoid mixing `\operatorname{round}(\cdot)` in Sections 1/4/7 with `\lfloor \cdot \rceil` in Sections 8/Appendix B).
2. **Figure filename vs. rendered number order (`main.tex` / `06_results.tex` / `07_ablations_and_scaling.tex`):**
   - `fig6_holdout3.pdf` appears as **Figure 4** (Section 6.6), while `fig4_risk_coverage.pdf` and `fig5_stress_and_scaling.pdf` appear as **Figures 5 and 6** (Section 7). All `\cref` links resolve properly, so readers see `Figure 1..6` in order, but noting this avoids confusion during revisions.
3. **Minor visual touches in Figures 2 & 5 (`build_figures.py`):**
   - `fig2_high_d_collapse.pdf` (p. 14): Legend entry `Empirical σ(D_fused)/σ_1` has tiny kerning overlap on `D_fused`.
   - `fig4_risk_coverage.pdf` (p. 26): Panel (c) orange bar labels (`0.25`, `0.15`, `0.04`, `0.29`, `0.07`) sit slightly tight against adjacent blue bars; nudging `x` by `+0.02` improves legibility.
4. **Underfull `\hbox` (badness 10000) in Appendix Table 12 (`09_appendix.tex:113–142`):**
   - Adding `>{\raggedright\arraybackslash}X` in the `tabularx` column spec (`\begin{tabularx}{\linewidth}{@{}l>{\raggedright\arraybackslash}X@{}}`) eliminates all 11 `Underfull \hbox` warnings in `tab:app-hparams` and makes wrapped code tokens much cleaner to read.
5. **Hyphenation consistency (`time series` vs. `time-series`):**
   - `01_intro`–`07_ablations` predominantly use open compound *"time series"* (no hyphen), whereas `08_limitations_conclusion.tex` uses hyphenated *"time-series"* throughout (including *"time-series panel clustering"* vs. *"time series panel clustering"* in the title and Section 3). Standardize to *"time series"* (or hyphenate only when used as a compound modifier).
6. **Table 1 caption wording (`tab_synthetic_v04.tex:5`):**
   - Caption notes `All Clean (n=125)` and `All +OOD (n=120, 16.7% OOD)` — briefly noting in a parenthetical that `HIST-3D` ($N=6{,}000$, 9.1% OOD, $n=5$) uses a different target background fraction explains why $120 + 5 = 125$ (`125 + 125` per method $\times 7 = 1{,}750$ runs).
7. **Check `tab_real_panels.tex`:** Confirmed already synced (`N=331`, `1,256`, `374`, `251` into `1,256`) in current `paper/tables/tab_real_panels.tex` (no stale `449`/`837` left in the table itself — only `01_intro.tex:44` still has stale `837`).

---

## 6. Actionable Owner Checklist for Phase 5.5 Fixes

- **`main.tex`:**
  - [ ] Expand Abstract (`L166–168`) with benchmark scale, headline quantitative results, `holdout3` verification, and honest boundaries (**[C5]**).
  - [ ] Relax float fractions (`\topfraction`, `\bottomfraction`, `\textfraction`, `\floatpagefraction`) and add `\FloatBarrier` before `\bibliographystyle` (**[C1]**).
  - [ ] Wrap `\textsc` macros (`L99–110`) with `\textnormal{\textsc{...}}` to eliminate the 3 `T1/cmr/m/scit` font warnings (**[M3]**).
- **`build_figures.py` (regenerate tables & figures):**
  - [ ] Emit `\begin{table}[htbp]` instead of `[t]` across all 9 `tab_*.tex` files (**[C1]**).
  - [ ] Fix all 5 formula/text errors in `fig1_pipeline.pdf` (`(1-\rho)/2`, Wavelet cosine, Bhattacharyya/$\sqrt{p}$-cosine, `L` vs `R` swap, `max(8, N)`) (**[C2]**).
  - [ ] Fix swapped `L`/`R` labels in `tab_ablations.tex:37–38` (**[C3]**) and replace `"Histogram ECDF"` with `"Sampled Approx. ECDF"` in `tab_scalability.tex:22` (**[M2]**).
  - [ ] Fix bar-label overlap & legend subscript clipping in `fig6_holdout3.pdf` (**[M6]**) and minor label spacing in `fig2` / `fig4`.
- **`writer-intro-method` (`01_intro.tex`, `02_related_work.tex`, `03_problem_and_metrics.tex`, `04_method.tex`):**
  - [ ] Fix `837` $\to$ `1{,}256` BDG2 buildings at `01_intro.tex:44` (**[C6]**).
  - [ ] Fix Overfull `\hbox`es at `03_problem_and_metrics.tex:61`, `04_method.tex:22`, `04_method.tex:91` (**[C4]**).
  - [ ] Add concise theoretical scope remarks to Prop. 4.1 (pairwise dependence / finite-$N$ MST) and Prop. 4.2 (coherent OOD correlation) (**[M4]**).
  - [ ] Add 2–3 sentences contrasting three-valued clustering with three-way/evidential clustering (and DBA/ROCKET) in `02_related_work.tex` (**[M5]**).
- **`writer-experiments` (`05_protocol.tex`, `06_results.tex`, `07_ablations_and_scaling.tex`):**
  - [ ] Fix clipped `111.36 pt` overfull at `05_protocol.tex:37` and `82.86 pt`/`43.49 pt` overfulls at `05_protocol.tex:10` + `5.71 pt` at `L26` (**[C4]**).
  - [ ] Fix `\texorpdfstring{$k$}{k}` in `05_protocol.tex:34` (**[M3]**).
  - [ ] Fix swapped `L`/`R` prose in `07_ablations_and_scaling.tex:24` (**[C3]**) and add `max(8, N)` to `\minms` in `07_ablations_and_scaling.tex:13`.
  - [ ] Clarify 8-point $k$-grid quantization vs. `oracle_k` in `05_protocol.tex:37` (**[M4]**) and 9m vs. 12m UEA rank in Figure 4 caption `06_results.tex:72` (**[M6]**).
- **`writer-disc-appendix` (`08_limitations_conclusion.tex`, `09_appendix.tex`):**
  - [ ] Fix `2.64`/`2.86` $\to$ `2.29`/`2.50` (7m zero-timeout ranks matching Table 3) at `08_limitations_conclusion.tex:15` (**[M1]**).
  - [ ] Fix `6.58 GiB` $\to$ `6.42 GiB` (`6,577.4 MB`) and `"histogram ECDF"` $\to$ `"sampled approximate ECDF"` at `08_limitations_conclusion.tex:26` & `09_appendix.tex:121` (**[M2]**).
  - [ ] Fix Stage-1 PLSCAN fallback (`max_p > 0`, not null-rejected) at `09_appendix.tex:124` and Stage-2 $n_r \le 3{,}000$ + 20% core-holdout $k$ at `09_appendix.tex:128` (**[M2]**).
  - [ ] Wrap Table 15 (`09_appendix.tex:233–253`) in `\resizebox{\linewidth}{!}` and fix all remaining overfull `\hbox`es in `08_limitations_conclusion.tex:43` and `09_appendix.tex:3,5,146,151,261,300` + `>{\raggedright\arraybackslash}X` in Table 12 (**[C4]**, **Minor #4**).
  - [ ] Standardize `\minms` notation and `"time series"` hyphenation (**Minor #1, #5**).

---

## 7. Post-Revision Verification & Sign-Off

Following the writer revision pass (#51, #52, #53), `reviewer-redteam` performed a full clean rebuild (`env -i HOME="$HOME" PATH="/usr/bin:/bin" make -C paper clean && make -C paper check`), log/BibTeX audit, programmatic number verification, and visual inspection of rendered pages (`pdftoppm -png -r 140`, temp PNGs deleted afterward).

### Verification Summary

| Check | Pre-Revision | Post-Revision | Status |
| :--- | :---: | :---: | :---: |
| LaTeX errors / undefined refs / undefined cites | `0 / 0 / 0` | `0 / 0 / 0` | **PASS** |
| LaTeX / Font / Package / Hyperref warnings | `5` | **`0`** | **PASS** |
| BibTeX entries cited / warnings | `40/40`, `0` warn | **`46/46`**, **`0` warn** (`0` unused, `0` missing) | **PASS** |
| Page layout (Main / Refs / Appendix) | 31 / 4 / 5 dumped / 6 (46 pp.) | **Main pp. 1–36 / Refs pp. 37–40 / App. pp. 41–46 (46 pp.)** | **PASS** |
| Tables 1–9 placed BEFORE References | FAIL (Tables 3–9 on pp. 36–40) | **PASS** (Tab 1 p.20, Tab 2 p.21, Tab 3 p.22, Tab 4 p.25, Tab 5 p.26, Tab 6 p.27, Tab 7 p.29, Tab 8 p.30, Tab 9 p.33) | **PASS** |
| `Overfull \hbox` ($> 2\text{ pt}$) | `18` (up to `111.36 pt`) | **`1`** (`49.88 pt` at `05_protocol.tex:37`; plus 1 invisible `1.05 pt` at `07_ablations_and_scaling.tex:13`) | **1 trivial fix** |
| Programmatic number spot checks (original 48 + 10 Abstract) | `44/48` PASS (`4` FAIL) | **`58/58` PASS (`0` FAIL)** | **PASS** |
| Visual audit (Title/Abstract p.1, Fig. 1 p.9, Fig. 4 p.28, Tab 9 p.33, Tab 15 p.45) | FAIL (4 errors in Fig. 1, Tab 15 clipped, Fig. 4 overlap) | **PASS** (all 5 Fig. 1 fixes verified, Tab 15 unclipped, Fig. 4 clean; only p.19 `05_protocol.tex:37` protrudes into right margin) | **1 trivial fix** |

### Checklist Disposition

- **[C1] Float pileup:** **RESOLVED.** All 9 tables and 6 figures appear inside their respective main-body sections prior to References (p. 37).
- **[C2] Figure 1 factual errors:** **RESOLVED.** Visually confirmed on p. 9: `(1 - \rho_{\mathrm{rank}})/2`, `Wavelet cosine`, `Bhatt. / \sqrt{p}-cos`, unswapped `L: unan. noise -> -1 (N1)` and `R: unconf. S1 -> -2 (N2)`, and `max(8, N)` in footer.
- **[C3] Swapped `L`/`R` labels in Table 8 & Section 7.2:** **RESOLVED.** Unswapped consistently across `tab_ablations.tex` and `07_ablations_and_scaling.tex:24`.
- **[C4] Overfull `\hbox`es & clipping:** **19 of 20 RESOLVED** (including Table 15 on p. 45, now unclipped and clean). **1 remaining line:** `sections/05_protocol.tex:37` (`49.88 pt` overfull where `\catchtt+\plscan,` protrudes into the right margin on p. 19 — trivial 1-line fix: add spaces or `\allowbreak` around `+`, e.g., `\catchtt+\allowbreak\plscan`).
- **[C5] Abstract:** **RESOLVED.** Expanded to ~220 words on p. 1 with all 10 quantitative claims programmatically verified (`10/10 PASS`) and all 3 honest boundaries stated clearly.
- **[C6] Stale `837` BDG2 host count (`01_intro.tex:44`):** **RESOLVED** (`1{,}256`).
- **[M1]–[M6] & Minor items:** **ALL RESOLVED** (`2.29`/`2.50` synced in `08_limitations_conclusion.tex:15`; `6.42 GiB [6,577.4 MB]` fixed at `08_limitations_conclusion.tex:26`; `"Sampled Approx. ECDF"` unified; `09_appendix.tex` Table 12 code-exact; `0` font/hyperref warnings; Prop. 4.1/4.2 scope remarks added; three-way/evidential clustering + DBA/ROCKET added & web-verified in `02_related_work.tex` & `references.bib`; Fig. 4 Panel (b)/(d) visual polish confirmed on p. 28).

### Final Verdict

**ACCEPT (Conditional on 1-line fix at `paper/sections/05_protocol.tex:37` for the remaining `49.88 pt` overfull `\hbox` on `\catchtt+\plscan,`).** Once that single line break is fixed and `make -C paper check` is re-run, the manuscript is publication-grade and **ready for arXiv v1 upload**.
