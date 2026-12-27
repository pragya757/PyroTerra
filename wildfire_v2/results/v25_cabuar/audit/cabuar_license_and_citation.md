# CaBuAr Dataset — Licence, Attribution & Citation Record

## Primary Paper Citation

```bibtex
@ARTICLE{cabuar,
  author={Rege Cambrin, Daniele and Colomba, Luca and Garza, Paolo},
  journal={IEEE Geoscience and Remote Sensing Magazine},
  title={CaBuAr: California burned areas dataset for delineation [Software and Data Sets]},
  year={2023},
  volume={11},
  number={3},
  pages={106-113},
  doi={10.1109/MGRS.2023.3292467}
}
```

- **Pre-print:** `https://arxiv.org/abs/2401.11519`
- **Version of Record:** `https://ieeexplore.ieee.org/document/10261881`
- **Upstream Data Credits:** ESA Copernicus Sentinel-2 Mission (L2A imagery) and CAL FIRE — California Department of Forestry and Fire Protection (ground-truth burned-area perimeters).

## Observed Licence Discrepancy Across Upstream Mirrors (Flagged Explicitly)

| Source | Reported Licence |
|---|---|
| `DarthReca/california_burned_areas` (`README.md` & HF `cardData`) | **`cdla-permissive-2.0`** (Community Data License Agreement — Permissive 2.0) |
| `DarthReca/california_burned_areas` (`california_burned_areas.py` `_LICENSE`) | **`OPENRAIL`** |
| `9334hq/california_burned_areas` (mirror `README.md` & HF `cardData`) | **`cc-by-nc-4.0`** (Creative Commons Attribution-NonCommercial 4.0) |

**Research Usage Policy:** This project uses **non-commercial academic research** strictly on data fetched from the primary author repository `DarthReca/california_burned_areas`. Raw HDF5 files and extracted rasters are **never redistributed or pushed to GitHub**.

## Reference Code Attribution

- `torchgeo/torchgeo` (`torchgeo/datasets/cabuar.py`) — **MIT License** (consulted strictly to confirm band order, MD5 digests, and HDF5 hierarchy; zero code copied).
