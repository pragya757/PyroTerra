# FireSR Download & Feasibility Report (PyroTerra V2.7A)

**Manifest:** `wildfire_v2/results/v27_firesr/download_manifest.csv`

## 1. Pre-Download Storage & Bandwidth Gate

| Metric | Value | Gate Result |
|---|---|---|
| Zenodo archive count | `1` monolithic file (`FireSR.tar.gz`) | Cannot download per-sensor or per-split |
| Compressed archive size | **`73.417 GB` (`68.375 GiB`)** | Exceeds safe buffer |
| Estimated extracted size | **`~85–120+ GiB`** | **Total needed `~168–190 GiB`** |
| Available local disk space | **`100 GiB`** | **FAIL — would exhaust disk!** |
| Measured Zenodo transfer speed | ~`1.2 MiB/s` (`200 MiB` in `174 s`) | **~`17+ hours`** for full `73.417 GB` |
| Official MD5 checksum | `md5:8f03c00e661cbf1d47e0a496fdca2558` | Recorded in manifest |

## 2. Scientific Collection Executed Instead

Using Zenodo's verified `HTTP 206 Partial Content` range support, we stream-peeked ONLY the first **`200.00 MiB`** (`bytes=0-209715199`):
- Audited **`3,256`** archive members (`FireSR/README.md`, **all `1,079` `mask/pre`**, **all `1,079` `mask/post`**, **all `1,079` `MODIS`**, and the first **`9` `S2/post`** GeoTIFFs).
- Preserved **`2` complete verified sample tuples** (`CA_2017_AB_204`, `CA_2017_AB_2418`: `S2/post`, `mask/pre`, `mask/post`, `MODIS`) totaling **`~38 MB`** under `wildfire_v2/data/raw/firesr/verified_samples/`.
- **Full `73.417 GB` archive intentionally NOT downloaded** — documented cleanly as `SKIPPED_DISK_AND_BAND_GATE` in `download_manifest.csv` (not silently skipped!).

## 3. Smallest Scientifically Useful Subset (If Larger Storage Becomes Available)

Because `FireSR.tar.gz` is sequential gzip (`S2/post` precedes `S2/pre`, `LULC`, and `Daymet`), selecting individual events without downloading most of the archive is not possible on Zenodo. On a machine with **`>= 250 GiB`** free disk (e.g., cloud VM or external SSD), download `FireSR.tar.gz`, verify `md5:8f03c00e661cbf1d47e0a496fdca2558`, and extract only `S2/{pre,post}`, `mask/{pre,post}`, and `MODIS` if targeting the 3-band track.
