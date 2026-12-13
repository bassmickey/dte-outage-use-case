# RUN_REPORT

## Milestones

| # | Milestone | Status |
|---|---|---|
| 1 | Scaffold | done |
| 2 | Real data ingest (census, EAGLE-I, Storm Events, stations) | next |
| 3 | Weather ingest (ASOS, NBS) | pending |
| 4 | Targets and M1–M3 | pending |
| 5 | Synthetic layer | pending |
| 6 | M4, M5 and sweep | pending |
| 7 | App | pending |
| 8 | Polish | pending |

**Next step:** Milestone 2. Implement `outage.ingest.{census,eaglei,storm_events,stations}`, then
run downloads in the background (EAGLE-I one year at a time with `--delete-raw`).

## Environment

- Built in a Linux cloud session, Python 3.12.3, 4 CPUs, 15 GB RAM.
- Repo: private `bassmickey/dte-outage-use-case`, branch `main` (mirrored to
  `claude/relaxed-heisenberg-jo2sol`).
- The session proxy blocks the GitHub Actions API, so CI results must be checked in the GitHub
  web page (Actions tab) until confirmed otherwise.

## Network host check (Milestone 1)

`python -m outage check-hosts` (a host counts as reachable unless the proxy denies it with 403/407):

| Host | Status | Reachable |
|---|---|---|
| https://pypi.org/simple/ | 206 | yes |
| https://files.pythonhosted.org/ | 404 (bare root) | yes |
| https://github.com/ | 400 (Range on root) | yes |
| https://api.github.com/ | 200 | yes |
| https://figshare.com/ | 202 | yes |
| https://api.figshare.com/v2/articles/24237376 | 200 | yes |
| https://ndownloader.figshare.com/files/42547705 | 206 (redirects to figshare R2 storage) | yes |
| https://www2.census.gov/.../CenPop2020_Mean_CO.txt | 206 | yes |
| https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/ | 200 | yes |
| https://mesonet.agron.iastate.edu/geojson/network/MI_ASOS.geojson | 200 | yes |

## Failed downloads

None yet. Failures are appended to `logs/failed_downloads.tsv` with URL and target folder.

## Results

To be filled in: data volumes per source, NBS columns found, best hyperparameters and
tuned-vs-default scores for M1–M5, key metrics, skill retained, coverage percentage.
