# Circuit condition and single outages: what the evidence says

This note sets the SYNTHETIC circuit-condition coefficients in `config/synthetic.yaml`. It covers
vegetation and trim cycle, equipment age and type, and AMI precursors. For each driver it asks
what the utility-reliability literature and DTE's public filings say about distribution outages,
and about single or small outages in particular. Detailed notes, with every source and page, are in
`docs/research/`: [vegetation](research/vegetation.md), [equipment](research/equipment.md),
[AMI precursors](research/ami_precursors.md) and [DTE public figures](research/dte_public_figures.md).
They were collected on 2026-12-13.

Labels used below: **[R]** a number stated in a cited source; **[D]** derived by arithmetic from
cited numbers; **[A]** an ASSUMPTION with no source.

## Bottom line

- **Vegetation is the best-evidenced condition driver, and the evidence includes DTE's own
  data.** Tree outages rise about 12% per year since the last trim
  ([Pan 2021](https://www.frontiersin.org/journals/applied-mathematics-and-statistics/articles/10.3389/fams.2021.769355/pdf)).
  DTE's enhanced-trim circuits had 0.54, 0.55, 0.68 and 0.77 times the tree outage events of
  untrimmed control circuits in years 1–4 after trimming [D from R, DTE 2023 Distribution Grid
  Plan, Exhibit 7.2.1.1]. The benefit is flat for two years and then fades, which fits a logistic
  regrowth curve.
- **Equipment age is well documented as a fleet statistic, much less as a failure model.** DTE
  publishes:
  - average pole age (48 years), with 49% past a 50-year life [R];
  - inspection reject rates by age (about 10% at 50 years, about 30% at 75) [R];
  - the porcelain cutout population (59,000 in 2018, 11,000 in 2021) [R].

  Weibull shapes per asset class come from old, low-quality sources (EPRI 2001, Osmose 1999). The
  share of equipment failures that produce a *single* outage is not published anywhere.
- **AMI precursors are real but weaker than the earlier demo assumed.**
  - No public source states the share of failures preceded by a detectable precursor.
  - PG&E's AMI transformer model flags only 18–32% of pre-failure samples.
  - ComEd reports just under 60% true positives at a 6-week horizon, and PG&E says that did not
    hold on unseen periods.
  - So the generator's "detectable" share falls from 0.70 (unsourced) to 0.40 [D/A].
  - Lead times of 3–21 days are consistent with the Texas A&M fault-anticipation case studies [R].
- **Event mix at DTE** (2021 Distribution Grid Plan, 5-year average, share of outage *events*):
  - trees and wind 21.8%;
  - equipment 20.8%;
  - unknown 25.5% [R].

  Condition can therefore move the rate of roughly 40% of events. The rest (weather without
  trees, animals, public, unknown) is outside the reach of trim and equipment data.

## 1. Vegetation encroachment and trim cycle

| Finding | Number | Source |
|---|---|---|
| Tree outages vs years since trim | +12% per extra year (ZINB coefficient 0.114) | Pan 2021, Midwest utility, 144 circuits [R] |
| High-sensitivity bound | Linear, about 5× more outages in year 12 than year 1 | Connexus Energy, T&D World 2017 [R] |
| DTE trimmed vs control, years 1–4 | Ratio 0.54 / 0.55 / 0.68 / 0.77 (flat, then +12.7%/yr) | DTE 2023 DGP Exhibit 7.2.1.1 [D] |
| DTE cycle target | 5 years overhead distribution; ETTP since 2016; 80% on cycle in 2023; 100% planned by end of 2025 | DTE 2023 DGP, 2026 DSP [R] |
| DTE trim volume | About 25,000 of 28,600–31,000 overhead miles in 2019–2023 (about 17.5% of miles a year) | DTE 2023 DGP p.14 [D] |
| Effective cycle in audit | 5–7 years | MPSC/Liberty audit, via news only (the primary text was blocked) [unverified] |
| Grow-ins as a share of tree outages | 0–2% in well-funded programs, 2–21% in utility surveys | Guggenmoos; EPRI 1008506 [R] |
| Off-right-of-way fall-ins | 44% to 86% of tree outages | EPRI 1008506 [R] |
| Leaf-on | Tree faults peak in summer (US, qualitative); 3–4× high-impact storm probability in summer at equal wind (UK) | EPRI 1008506; Manning et al. 2025 [R] |
| Gust slope for tree outages | Not published for US distribution | — [A] |
| Small outages | Grow-in, vine and secondary outages interrupt few customers per event (CI/outage ratio 0.06–0.68); fall-ins interrupt many (1.43) | EPRI 1008506 Table ES-1 [D] |

**How the generator uses it.**
- Each circuit has a trim history: a capacity-limited program picks the most overdue circuits each
  year, with noise.
- Encroachment `E` rises logistically in growing-season years since the last trim (midpoint 4
  years, slope 1.2 per year). Growth scales with REAL canopy and a hidden per-circuit growth factor.
- `E` multiplies the single rate by up to e^0.5 ≈ 1.65 (`b_veg`). It also enters a
  wind × encroachment × leaf-on term (`b_veg_wind`, [A]).
- Hidden truth uses the growth factor. The model feature `veg_encroach_est` uses the same curve
  without it, as a planner would compute it from trim dates and canopy maps.

## 2. Equipment age and type

| Asset | Count basis | Weibull β / η (years) | Evidence |
|---|---|---|---|
| Wood pole | About 32 per overhead mile [D] | 4.0 / 60 | Osmose 1999 reject curves fit [D]; EPRI β≈4.3; DTE average age 48, 49% over 50 years, reject 10% at 50 and 30% at 75 years [R] |
| Overhead transformer | About 1 per 5 customers [D, 451,919 transformers / 2.2M customers] | 1.4 / 160 | EPRI 1001873 aging multiple [D]; about 0.4%/yr at 25 years [D]; PG&E/ComEd about 0.5%/yr [R] |
| Fuse cutout | 1.5 per transformer [D, 668,000 / 452,000] | 1.1 / 120; porcelain ×3 [A] | EPRI β≈1 [D]; DTE porcelain S&C units 59,000 → 11,000 in 2018–2021 [R] |
| Surge arrester | 1 per transformer [A] | 2.0 / 28; gapped SiC ×2 vs MOV [A] | EPRI 2.9× aging multiple [D]; onset 10–13 years (Darveniza 1996) [R] |
| Conductor | 10 segments per overhead mile [A] | 1.3 / 90; covered ×0.7 for tree contact [D] | EPRI [D]; DTE small wire averages 70+ years [R]; Eversource laterals 1.67 vs 2.47 outages, covered vs bare [R] |

Programs [R]:
- pole inspection every 10 years, physical test at 20+ years;
- replacement of rejected poles;
- DTE's porcelain cutout replacement 2018–2021.

Failed units are replaced, which resets their age. The circuit's daily equipment hazard
`H` is the sum of the asset hazards. It moves the single rate with an elasticity of 0.25
(`b_equip`, [D]: equipment is about 21% of events). It also raises the chance of an incipient
AMI episode.

**Not found:**
- the share of each failure type that causes a single or small outage (DTE defines a small outage
  as fewer than 10 customers, below the transformer level [R]);
- DTE's overhead transformer age profile;
- the share of DTE cutouts that are porcelain.

All three are [A].

## 3. AMI precursors

| Finding | Number | Source |
|---|---|---|
| Share of failures with a detectable precursor | Not published. PG&E model flags 18–32% of pre-failure samples; ComEd true positive rate just under 60% at 6 weeks | PG&E EPIC 3.20 final report §3.7.6; T&D World 2018 [R] |
| Lead time | Hours to weeks: 18 days (jumper), 10–11 days (connector), 7 days (transformer winding), 3 days (arrester) | Texas A&M DFA / EPRI case studies [R] |
| Activity within an episode | Intermittent: about 6 of 18 and 4 of 8 days active | Same cases [D] |
| Healthy-circuit momentaries | About 0.18 per circuit-day (one feeder) | Benner 2023 [D] |
| Last-gasp reception | 21–32.5% of last gasps reach the utility; restores over 90% within 5 minutes | ComEd 2012 RF-mesh test [R] |
| Meter read success | DTE about 99.5% (from 96%) | DOE SGIG case study, 2012 [R] |
| False positives | Top-ranked precision 64–69% after human review; test-set precision 4–10% | PG&E [R] |
| Precursor rate vs asset age | No source | — [A] |

**How the generator uses it.** An incipient episode starts with a probability that rises as
hidden health worsens. Hidden health now falls with equipment hazard and encroachment, so AMI
precursors are tied to equipment condition, as the request asked. This link is [A]: no source
ties precursor frequency to age, though failures do concentrate in older equipment. Only 40% of
episodes leave a meter signature.

## 4. Real data for circuit condition

| Field | Source | Status |
|---|---|---|
| Tree canopy at the circuit location | NLCD Tree Canopy Cover (USFS), MRLC GeoServer WCS 1.0.0, annual, about 38 m in EPSG:3857, public domain | **REAL**, sampled within 400 m of each synthetic circuit point |
| Development era of the circuit's tract | ACS 2019–2023 5-year table B25034 "Year Structure Built", Census table-based summary file (no key) | **REAL proxy**: sets each circuit's equipment install era. The ages themselves are SYNTHETIC |
| Trim cycle, program volume, pole ages, reject rates, cutout program | DTE Distribution Grid Plans 2021 and 2023, Distribution System Plan 2026 | **REAL aggregates** that calibrate SYNTHETIC records |
| Census API | api.census.gov | Not used: it now requires a key (checked) |
| Tree height near lines | Meta/WRI 1 m canopy height (CC BY 4.0) | Not used: tiles of 270–810 MB each (about 10 GB for the territory) and raster libraries beyond the project's Windows-safe stack |
| Lines and substations | OpenStreetMap (Overpass, Geofabrik) | Not used: both hosts reset the connection from this session even though its network policy is unrestricted, so the block is on the sites' side |
| Michigan PSC pages and audit | www.michigan.gov | Not used: 403 "Access Denied" from the site. DTE's own copies of its plans were used instead |
| EIA-861 reliability | eia.gov | Context only: DTE SAIDI/SAIFI 2015–2024 in [DTE public figures](research/dte_public_figures.md) |

## 5. From evidence to coefficients

| Config key (`config/synthetic.yaml`) | Value | Basis |
|---|---|---|
| `condition.trim.target_cycle_years` | 5 | [R] DTE |
| `condition.trim.capacity_share_by_year` | 0.11 → 0.14 (2016) → 0.175 (2019) | [D] 2019+ from 25,000 mi / 5 yrs; [R] ETTP 2016; [A] before 2016 |
| `condition.trim.initial_last_trim_years` | 0–12 years in 2008 | [A] builds a pre-ETTP backlog |
| `condition.vegetation.logistic_midpoint_yrs`, `logistic_slope` | 4.0, 1.2 | [D] fitted to the DTE trimmed/control ratios and Pan 2021; values [A] |
| `condition.vegetation.residual_after_trim` | 0.03 | [R] grow-ins 0–2% in funded programs |
| `condition.vegetation.growth_season` | DOY 120–270, peak 175 | [A] growth outages peak in June–July [R] |
| `condition.equipment.assets.*` | see section 2 | [R]/[D]/[A] as marked there |
| `condition.equipment.inspection_cycle_years`, `reject_rate_points` | 10; {50: 0.10, 75: 0.30} | [R] DTE 2026 DSP |
| `condition.equipment.porcelain_cutout_program` | 2018–2021, 81% replaced | [R] 59,000 → 11,000 |
| `singles.b_veg` | 0.50 | [D] trees about 22% of events, tree outages about 2.9× at 8 years; concentrated in small outages |
| `singles.b_veg_wind` | 0.25 | [A] |
| `singles.b_equip` | 0.25 | [D] equipment about 21% of events |
| `ami.detectable_fraction` | 0.40 (was 0.70) | [D] PG&E, ComEd |
| `ami.incipient.duration_days` | 3–21 | [R] lead times consistent |
| `ami.pct_meters_reporting` | mean 0.99 | [R] DTE about 99.5% |

## 6. Limits

- No public source separates *single* outages by cause. Every link from a cause share to a
  single-outage coefficient is [D] or [A].
- Weibull parameters are old and low-quality, and the generator's hazards are illustrative.
- DTE's figures are self-reported (the trimmed vs control comparison is DTE's own study), and the
  independent audit text could not be reached.
- The size of the condition uplift that M4/M5 measure is set by these coefficients. It shows what
  the evidence-based assumptions imply, not what DTE's real data would show. Real trim records,
  asset registers and outage-cause codes are needed to measure it.
