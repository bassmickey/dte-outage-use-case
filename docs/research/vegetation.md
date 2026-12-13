# Vegetation encroachment, trim cycles and distribution outages: evidence for the synthetic generator

Scope: overhead distribution, normal (non-major-event) weather unless stated. Downloads are in the research session's download folder. "Derived" means I computed it from the source's numbers; the arithmetic is shown. Page and table references are to the file as I opened it.

## 1. Findings by sub-topic

### 1a. Regrowth and clearance

- **Verified: no published ft/yr regrowth number was found.** The searches turned up only utility prescriptions (below) and a general "1.5-2 ft/yr" figure in a snippet I did not open (see Unverified). Practice is to prune for the cycle length, not to a fixed clearance: "prune for the maintenance cycle duration, not for a specific clearance... clearance provided is species specific" ([Guggenmoos, How Can Regulators Support & Improve Utility VM? Part 3, T&D World 2012](https://www.tdworld.com/vegetation-management/article/20957488/how-can-regulators-support-improve-utility-vm-part-3), body text). Purdue Extension says the same: with a 3-year cycle the arborist prunes back farther than the clearance minimum to cover anticipated growth ([Purdue FNR-512-W](https://www.extension.purdue.edu/extmedia/FNR/FNR-512-W.pdf), p. 7-8). Quality: extension and trade-press guidance, qualitative.
- **Survey clearance norms.** In an EPRI survey the majority of utilities use 10 ft clearance, with a range of 5-20 ft, and the overwhelming majority trim on 3-5 year cycles ([EPRI 3002006781, Distribution Grid Resiliency: Vegetation Management, 2015](https://restservice.epri.com/publicdownload/000000003002006781/0/Product), Sec. 2 "Clearance Programs" and "Trim Cycle Programs"). Quality: EPRI interview survey of about 26 utilities, good.
- **Eversource (CT) specs.** Scheduled maintenance trimming (SMT) on a 4-5 year cycle removes limbs within 8 ft to the side, 10 ft below and 15 ft above the wires. Enhanced tree trimming (ETT) removes trees and brush within 8 ft to the side ([Cerrai, Watson, Anagnostou, preprint 2019](https://www.eversource.uconn.edu/wp-content/uploads/2019/03/Manos_ETT_cerrai.pdf), Introduction, lines 10-17). Maryland rule RM43 requires a 4-5 year cycle with 10 ft horizontal clearance for 14-35 kV and "blue sky" vertical clearance ([Versar MERTT 2026](https://dnr.maryland.gov/pprp/Documents/MERTT_2026_RM43_Outage_Report_Final_080626_VSR.pdf), Table 1, p. 2).
- **Breach curve.** Guggenmoos's Alberta data (clearance measured at over 43,000 pruned sites, growth then forecast by conifer or deciduous type and crown or lateral growth) show about 10% of sites breaching the limit of approach by the end of the 3rd growing season. Deferring 3 more years pushes that to over 90%. He also says a tree touching a single conductor rarely faults; faults need phase bridging, so outage statistics would not show a problem until about year 5 on a 3-year design ([Why Asset Management Leads to More Tree-Caused Interruptions, T&D World](https://www.tdworld.com/vegetation-management/article/20962825/why-asset-management-leads-to-more-tree-caused-interruptions), body text). Quality: single author, one service area, chart not tabulated. Treat as the shape of a logistic breach curve, not as Michigan numbers.
- **Phase-bridging physics.** A limb generally must bridge two conductors across less than about 4-6 ft to start a low-impedance fault. A growing limb touching one conductor usually has too much impedance to fault ([EPRI 1008506, Power Quality Implications... Tree Faults, 2005](https://restservice.epri.com/publicdownload/000000000001008506/0/Product), Sec. 5 "Wind and Trees", p. 5-19). Implication: encroachment ("E") raises fault probability nonlinearly, and contact does not equal outage.
- **Deferred work.** The same author cites Browning and Wiant: pruning deferred 3-4 years raises cost 40-69% (secondary citation, same article).

### 1b. Outage rate vs years since trim

- **Pan 2021, Midwestern US utility.** The data are 431 vegetation-caused non-storm outages on 144 circuits, 2012-2016, on a 7-year cycle. A zero-inflated negative binomial mixed model gives a coefficient of 0.114 per growth year (p=0.018); Poisson/NB/ZIP give 0.096-0.097. That is exp(0.114) = 1.12, or about +12% outages per extra year since trim. Growth years 6 and 7 had significantly more outages, and the paper recommends a 6-year cycle ([Pan, Frontiers Appl. Math. Stat. 7:769355](https://www.frontiersin.org/journals/applied-mathematics-and-statistics/articles/10.3389/fams.2021.769355/pdf), Sec. 4.2, Tables 3-5, pp. 4-6). Quality: peer-reviewed, real data. The mixed model is fitted only on circuit-years with at least one outage, so the slope is likely biased low. Derived multipliers relative to year 0: 1.0 / 1.26 / 1.58 / 1.98 / 2.49 at 0 / 2 / 4 / 6 / 8 years.
- **Connexus Energy (MN co-op), 2011-2015, major event days excluded.** Tree outages per circuit rose by about 0.19 per year since last maintenance (trend slope 0.1917). About five times as many outages occurred per circuit in year 12 as in year 1, and the fit was very tight. The share of customers interrupted rose 1.24 percentage points per year, reaching nearly 21% at 12 years. Outage duration (CAIDI) barely changed with age ([Connexus, T&D World 2017](https://www.tdworld.com/vegetation-management/effect-cycle-length-tree-related-outages), Figs. 1-3 and text). Quality: utility analysis, not peer reviewed, and exposure per age bin is not shown. Derived: a linear model with a 5x ratio between years 12 and 1 gives intercept about 0.335 and rate(t) ≈ 0.335 + 0.192t. Relative to year 0 that is about 1 + 0.57t, i.e. 2.1 / 3.3 / 4.4 / 5.6 at 2 / 4 / 6 / 8 years. This is the high-sensitivity bound.
- **DTE's own ETTP data (best Michigan evidence).** Tree-related outage events on ETTP-trimmed circuits changed -27.3%, -15.2%, +9.4%, +36.7% in years 1-4 after trimming, relative to each circuit's own 3-year pre-trim average. Non-ETTP control circuits changed +34.8%, +53.4%, +60.5%, +77.3% over the same years. DTE's "difference" row (-62.1, -68.6, -51.1, -40.6) is a percentage-point difference. The number of trimmed circuits is 1,549 / 1,228 / 754 / 298 by year ([DTE 2023 Distribution Grid Plan](https://www.dteenergy.com/content/dam/dteenergy/deg/website/common/about-us/company-information/distribution-system-plan/Final%202023%20DTE%20Electric%20Distribution%20Grid%20Plan.pdf), Sec. 7.2 Exhibits 7.2.1.1-7.2.4.1, pp. 58-60). Derived ratio of ETTP to control: 0.54, 0.55, 0.68, 0.77 for years 1-4. Normalised to year 1 that is 1.00 / 1.03 / 1.26 / 1.43, about +12.7% per year compounded (years 1 to 4). That matches Pan's +12%/yr. The shape is flat for 2 years, then rising, which is consistent with a logistic encroachment curve. Customer interruptions and customer-minutes show the same decay in benefit (e.g. CI difference -66.3 / -76.6 / -64.6 / -52.4). Wire-down difference was -53.0 / -60.0 / -38.9 / -8.7: the benefit for the most damaging events fades fastest. Quality: utility self-report with a control group, and later years have fewer circuits. The baseline is a mix of overdue circuits, so year-1 benefit is overstated relative to a steady cycle. All of this is for tree outages in total, not just grow-ins.
- **Guikema, Davidson, Liu 2006 (Duke Power).** Negative binomial GLM and Poisson GLMM. Shortening the cycle by 1 year system-wide would cut about 0.9 outages per circuit over the 43-month record ([IEEE Trans. Power Delivery 21(3):1549](https://data.zhenzhi.com/details/1/902455487), abstract only; full text not opened). Quality: abstract-level only.
- **Radmer et al. 2002 (IEEE TPD 17(4):1170).** The abstract says the multivariable linear model predicted unknown failure rates best, ahead of exponential regression and a neural net ([listing](https://www.bohrium.com/paper-details/predicting-vegetation-related-failure-rates-for-overhead-distribution-feeders/812428292563927043-3857)). Full paper not opened. Cerrai et al. (Intro, lines 30-34) cite it as showing failure rates rising between years 3 and 7 on an 8-year cycle, with high scatter.

### 1c. Cycle norms and DTE's own cycle

- Typical cycle norms are 3-5 years (EPRI survey, above). Purdue says cycles typically run 3-7 years, shorter where growing seasons are longer or growth is faster (Purdue FNR-512-W, p. 8). Maryland mandates 4-5 years. Guggenmoos argues for roughly 3 years in his Alberta system.
- **DTE (primary: its own plan).** The Enhanced Tree Trimming Program (ETTP) has been in place since 2016. 80% of the system was on a 5-year cycle as of Sept 2023, with a goal of 100% by end of 2025. About 25,000 of 31,000 overhead circuit miles were trimmed in the last 5 years, with 1,200+ trimmers and over $800M invested since 2019. Herbicide treatments have been used since 2018. DTE is developing a LiDAR-based variable-cycle model. 2024-28 ETTP capital is $573M. DTE states that "nearly two-thirds of all outage minutes (storm and non-storm)" are caused by trees ([DTE 2023 DGP](https://www.dteenergy.com/content/dam/dteenergy/deg/website/common/about-us/company-information/distribution-system-plan/Final%202023%20DTE%20Electric%20Distribution%20Grid%20Plan.pdf), pp. 53-54, 58-62, and the status table early in the plan). Quality: utility regulatory filing.
- **MPSC/Liberty audit (secondary).** Per press coverage, the 2024 audit found DTE's target is 5 years with an effective cycle of 5-7 years, and Consumers' effective cycle about 10 years from a backlog. In Feb 2026 the PSC said DTE is funding a 5-year cycle and asked it to study 4 years ([Great Lakes Echo, 9 Mar 2026](https://greatlakesecho.org/2026/03/09/utilities-ramp-up-tree-trimming-to-address-long-standing-reliability-problems/)). Quality: news article. The MPSC press release and the Liberty report PDF returned "Access Denied" from the proxy, so the primary audit text was not seen.
- **Backlog effect.** The Pan, Connexus and DTE evidence above is the backlog effect: effective cycle above target raises tree outages by roughly 12% per extra year, more steeply once past about year 4 (DTE ETTP vs control). Guggenmoos adds that the breach share jumps from about 10% to over 90% across 3 years of deferral.

### 1d. Share of outages from trees; fall-ins vs grow-ins

- **DTE:** nearly two-thirds of outage minutes are tree-caused (DTE DGP, above). No DTE event-count share was found. For comparison, Consumers says trees are about 40% of its outages (Great Lakes Echo, above, quoting a company spokesperson).
- **Grow-in share is small.** Reported shares of tree outages that are growth: BGE under 2%, Eastern Utilities Associates 2%, Niagara Mohawk 14% (mostly on services), BC Hydro 12%, and a Southeastern US utility 21.1% of outages with only 14.4% of CI ([EPRI 1008506](https://restservice.epri.com/publicdownload/000000000001008506/0/Product), Sec. 2, pp. 2-3 to 2-6 and Table ES-1/2-1). A broader EPRI summary says growth is normally under 15% of permanent interruptions (Executive Summary, p. ix). Guggenmoos: well-funded programs see 0-2% grow-ins, below 5% means the pruning program is adequate, and 10% or more means it is not sustainable ([T&D World 2013](https://www.tdworld.com/vegetation-management/article/20963064/what-trees-cause-service-interruptions); [Part 3](https://www.tdworld.com/vegetation-management/article/20957488/how-can-regulators-support-improve-utility-vm-part-3)). He also cites 85-98% of tree outages coming from tree failure (branch, trunk or uproot).
- **Outside the trim zone.** Niagara Mohawk 2000 survey: 86% of permanent tree faults came from outside the trim zone (±10 ft). In a 250-outage sample, 75% came from outside the trim zone. Duke Power 1995: 73% of tree outages were whole trees falling, and 86% of those came from outside a 30-ft ROW (EPRI 1008506, pp. 2-3 to 2-4). Southeastern utility (outage share %): tree from outside ROW 26.0, limb from outside ROW 18.0, tree growth 21.1, tree inside ROW 12.6, limb inside ROW 8.7, vines 10.0, tree on secondary 3.6 (Table ES-1). So about 44% of its tree outages came from outside the ROW, and about 52% (growth + inside-ROW + vines) were potentially trim-sensitive. Maryland's MERTT: "volunteer" off-ROW trees caused a majority of outages (2010 and 2020 reports, via 2026 report fn. 4, p. 2). 81% were whole-tree or limb failures (p. 20), and 84% of investigated failures showed no external defect (fn. 4). Caveat: MERTT covers under 10% of Maryland's vegetation outages (Table 2, p. 6). A 2026 Virginia study of 844 usable tree-failure outages found most were live-trunk failures and 46% had no visible defect ([Musick et al., Arboriculture & Urban Forestry 52(4):404](https://auf.isa-arbor.com/content/52/4/404), abstract). Quality: all utility-sample surveys, wide variation.
- **Texas survey.** Utilities' answers on the percentage of outages from whole trees outside the ROW ranged from under 1% to 80%, and respondents mixed denominators ([Quanta hazard-tree report, PUCT docket 38339](https://interchange.puc.texas.gov/Documents/38339_157_664036.PDF), Q14, pp. 34 and the answers section). Quality: low, as the report itself says.

### 1e. Leaf-on seasonality

- Tree faults peak in summer and are lowest in winter or fall at Duke Power and at two other utilities ([EPRI 1008506](https://restservice.epri.com/publicdownload/000000000001008506/0/Product), Sec. 2, "Season", Figs. 2-7 and 2-8). Quality: qualitative, with monthly charts.
- A study of vegetation outages at a US utility finds growth-related outages (no recorded weather) peak in June-July, with a strong seasonal signature and small variance. Weather-related vegetation outages per extreme-weather event were also highest in summer (June), even though winter has more extreme weather events ([Doostan, Sohrabi, Chowdhury, arXiv:1807.06180](https://arxiv.org/pdf/1807.06180), Sec. on growth-related model, Figs. 3 and 6). Quality: preprint, no ratios given.
- **Quantified in the UK, not the US.** For the same max wind of 30 m/s, the probability of a high-impact outage event is 3-4x higher in summer than winter (0.2 vs 0.6-0.8). Combined with wet soil and unusual wind direction it reaches 4-5x ([Manning et al., Commun. Earth Environ. 6:217, 2025](https://www.nature.com/articles/s43247-025-02176-6), Sec. "Influence of seasonal factors", Fig. 4 and Fig. 6 discussion). Quality: peer-reviewed. It is a regional storm-level probability with a ceiling effect, so it overstates per-circuit multipliers.
- Cerrai et al. note that most of their Connecticut storm dataset is leaf-on, and they include LAI as a predictor (Sec. 2.1-2.3).

### 1f. Wind and gust interaction

- Wind pressure on a crown rises with speed squared; Goodfellow's plot spans about 0.01 to 10 lb/sq ft, three orders of magnitude, across the relevant wind range, and sail area can fall by more than 50% as wind speed increases. Trees beyond the maintained corridor fail in high winds ([Goodfellow, Effect of Wind in the Utility Forest, T&D World 2020](https://www.tdworld.com/vegetation-management/article/21120419/effect-of-wind-in-the-utility-forest)). Quality: expert article, no outage-rate regression.
- EPRI/Duke: weather, especially wind, strongly affects the likelihood that a fault is tree-caused (EPRI 1008506, Sec. 2, Chow and Taylor 1993 summary, p. 2-8).
- **Not found:** a US distribution study giving log-rate vs gust slope for tree outages. The Connecticut Outage Prediction Model papers use gust and duration-above-threshold (9 m/s wind; 18 and 27 m/s gust) as predictors but publish no parametric coefficient (per the search result for Wanik et al.; the PDFs were not opened). So `b_veg_wind` is an assumption.
- Enhanced trimming reduces storm outages: 16-48% fewer outages in storms (Cerrai et al., abstract), and a 35% reduction in trouble spots for Hurricane Sandy (EPRI 3002006781, "preliminary analysis").

### 1g. Single-customer vs feeder-level effects

- No source studies "single" outages specifically. Indirect evidence from the Southeastern utility (EPRI Table ES-1): trees on secondaries are 3.6% of outages but 0.2% of CI. Growth is 21.1% of outages but 14.4% of CI (ratio 0.68). Vines are 10.0% of outages but 3.6% of CI (0.36). Outside-ROW tree fall-ins are 26.0% of outages but 37.2% of CI (1.43). Derived: grow-in, vine and secondary outages are small (few customers) while fall-ins from outside the ROW are large. Niagara Mohawk reported most growth outages were on services (EPRI 1008506, p. 2-4). Connexus: affected-customer share rises with years since trim but outage duration does not.
- Implication: apply `b_veg*E` mainly to the lateral, fuse and service-level (single/small) outage class, and keep the gust-driven fall-in part (mostly outside the ROW, independent of trim age) as a separate wind term that hits larger sections.

## 2. Suggested generator parameters

| Parameter | Suggested value or range | Basis |
|---|---|---|
| Target trim cycle | 5 yr (DTE ETTP standard); 4 yr as a sensitivity | DTE DGP 2023 (5-year cycle); Great Lakes Echo (PSC studying 4); EPRI (3-5 typical) |
| Effective cycle (backlog) | circuit-level draw: 80% on 5 yr, 20% at 6-8 yr (DTE audit-era 5-7 yr) | DTE DGP (80% on cycle in 2023); Great Lakes Echo (audit 5-7 yr). The 80/20 split is a simplification (ASSUMPTION) |
| Clearance at trim (side) | 10 ft (range 8-15) | EPRI survey (10 ft majority, 5-20 range); Eversource 8 ft; MD 10 ft at 14-35 kV. DTE's own spec was not retrieved (ASSUMPTION) |
| Regrowth into clearance | ~1-3 ft/yr effective (ASSUMPTION); better to define E directly (below) | No verified ft/yr figure. Pruned "for the cycle duration" (Guggenmoos, Purdue) |
| Residual E just after trim | E0 ≈ 0.0-0.05 | Guggenmoos (0-2% grow-ins in funded programs); Connexus year-0 intercept about 13% of year-12 rate (derived). ASSUMPTION |
| E(t) form | logistic in growing-season years: E = 1/(1+exp(-k(τ-τ50))), τ50 ≈ 4 yr, k ≈ 1.2/yr for a 5-yr target; scale τ50 by species/canopy (fast growers ≈ 0.7×, low canopy ≈ 1.3×) | Shape from Guggenmoos breach curve (10% at yr 3, over 90% at yr 6 for a 3-yr design) and the flat-then-rising DTE ETTP ratio. Numeric values are fitted by me (ASSUMPTION). τ counts growing-season years only |
| Years until first contact | about 3 (first breaches); median breach about 4-5; most sites breached by 6-7 | Guggenmoos; Pan (growth years 6-7 significant on a 7-yr cycle); Radmer via Cerrai (rising 3-7 yr) |
| Tree-outage multiplier vs years since trim (all tree outages, relative to year 0) | 0: 1.0 / 2: 1.06 / 4: 1.6 / 6: 2.6 / 8: 2.9 (central). Low (Pan, +12%/yr): 1.0 / 1.26 / 1.58 / 1.98 / 2.49. High (Connexus linear): 1.0 / 2.1 / 3.3 / 4.4 / 5.6 | Central comes from my logistic with b_veg=1.6 and an E-sensitive share of 0.5 (printed multiplier on the E-driven part alone: 1.0 / 1.13 / 2.2 / 4.3 / 4.8). Check against DTE ETTP: year 3/year 1 = 1.2 (obs 1.26), year 4/year 1 = 1.6 (obs 1.43) |
| E-sensitive share of tree outages | 0.4-0.55 (default 0.5) | Derived from the Southeastern utility split (growth+vines+inside-ROW about 52%). Guggenmoos suggests much lower for well-funded programs, so allow a lower value for on-cycle circuits (ASSUMPTION) |
| `b_veg` (log-rate per unit E, E-driven component) | about 1.6 (range 1.0-2.2) | Calibrated to the multipliers above (ASSUMPTION) |
| Outside-ROW fall-in component | independent of E; 35-45% of tree outages, gust-driven | EPRI Table ES-1 (about 44%), NiMo 75-86%, Duke 86% of whole-tree falls. Wide range across utilities |
| Leaf-on multiplier on the wind term | 2-3 (UK event-level evidence 3-4 is likely inflated by saturation) | Manning 2025 (3-4× at 30 m/s); EPRI/Doostan qualitative. Value is an ASSUMPTION |
| `b_veg_wind` (E×leaf_on×z(gust)) | about 0.3-0.5 per SD of gust on the E-driven term, on top of a base gust slope of about 0.4-0.6 per SD for fall-ins | No published slope found; physics (pressure ∝ V²) and the DTE ETTP storm-benefit fade support a positive interaction. ASSUMPTION, calibrate so tree outages at z=+2 gust in leaf-on are about 3-5× calm days |
| Leaf-on window (Michigan) | mid-May to mid-Oct, with 2-week ramps; E growth concentrated May-Sept (peak Jun-Jul) | Ann Arbor average freezes May 11 / Oct 4 (almanac search snippet, unverified); Doostan (growth outages peak Jun-Jul). Window is an ASSUMPTION |
| Single-outage effect | E and vines act on lateral/fuse/service outages; fall-ins and gusts drive multi-customer events | EPRI Table ES-1 CI/outage ratios (derived) |

## 3. Unverified (treat as ASSUMPTION)

- Annual regrowth of "1.5-2 ft per year" as a general benchmark; clearance of 12 ft (up to 20 ft for fast growers) in a California city's plan. Both came from search-result snippets (Shasta Lake WMP and others) that I did not open.
- The Ann Arbor freeze dates (May 11 / Oct 4, 145 days). From an almanac snippet; I could not open the NWS Detroit page's freeze-date image.
- DTE's "60% fewer outages in trimmed areas" and MPSC "74% fewer outages" quotes: from news snippets only. Use the DGP exhibits instead.
- "Year 0" residual outages even right after a trim: a snippet from an industry article, not opened. Connexus's intercept supports it only indirectly.
- Wind: "outages rise sharply above Force 7" and the exponential-in-wind fits from Pacific Northwest transmission data: snippets only.
- MPSC/Liberty audit specifics (5-7 yr effective cycle, backlog) come from news coverage, not the audit.
- Guikema 2006 and Radmer 2002 are abstract-level only.

## 4. Sources checked

Opened and used:
- Pan 2021 (Frontiers)
- Connexus (T&D World 2017)
- DTE 2023 Distribution Grid Plan (274-page PDF)
- EPRI 3002006781 (2015)
- EPRI 1008506 (2005)
- Cerrai, Watson, Anagnostou preprint (UConn)
- Versar MERTT 2026 (Maryland)
- Manning et al. 2025 (Nature Commun. Earth Environ.)
- Doostan et al. arXiv:1807.06180
- Quanta/Texas PUC docket 38339
- Purdue FNR-512-W
- Musick et al. 2026 abstract and introduction (AUF)
- Guggenmoos and Goodfellow T&D World articles
- Great Lakes Echo 2026
- DTE treetrim page (little useful content)

Blocked or unusable:
- michigan.gov (MPSC audit press release; Liberty Part Two report PDF): Akamai "Access Denied".
- detroitmi.gov PDF on ETT clearing: returned an error page.
- auf.isa-arbor.com/content/37/4/147 (wind-loading paper): 404.
- Newcastle press release: 404.
- arXiv:2503.09239 (the PDF returned only 3 pages; not used).
- Radmer 2002 and Guikema 2006 full texts: paywalled, not attempted (abstracts only).
- No web caches or mirrors were used.

Suggested follow-ups: pull MPSC case U-20836 and later DTE tree-trim annual reports (mi-psc.my.site.com docket) for DTE's ETTP clearance spec and tree-outage counts, which could not be reached through the proxy in this run.
