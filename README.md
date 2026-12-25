# Beam candidate sets with miss-rate control for millimeter-wave beam management

Code for the manuscript *"Beam candidate sets with miss-rate control for millimeter-wave beam management: offline calibration, closed-loop tracking and audited adaptation on real measurements"* by Firas H. K. AL-Fadhli, Sarmad Hameed Khazaal AL-Fadhli and Yaseen Naser Jurn (manuscript in preparation).

The code builds candidate beam sets for a 64-beam 60 GHz codebook whose miss rate (no swept beam within 1 dB of the best beam) is held near a chosen level, and evaluates them on real DeepSense 6G measurements:

- **Offline sets** (Set B or position inputs): LAC, APS, RAPS and a calibrated top-K rule, with set sizes rounded up to configurable sizes.
- **Closed-loop tracking**: teacher-forced versus rollout-based (closed-loop) calibration.
- **Audited hybrid tracking**: the calibrated model set joined with a local window around the served beam, whose radius is updated from random full-sweep audits (inverse-probability-weighted ACI).

## Data

The measurements are **not** included. DeepSense 6G is released under CC BY-NC-ND 4.0 and may not be redistributed. Register at <https://www.deepsense6g.net/>, obtain the download links for scenarios 8, 9, 23, 31, 32, 33 and 34, and pass them as environment variables `DS_LINK_<scenario>` (see `code/data/fetch_deepsense.py`). Only the CSV files, mmWave power vectors and GPS files are extracted.

Please cite the dataset: A. Alkhateeb et al., "DeepSense 6G: A large-scale real-world multi-modal sensing and communication dataset," *IEEE Commun. Mag.* 61(9) (2023) 122-128.

## Layout

| Folder | Content |
|---|---|
| `code/data/` | download and partial extraction (`fetch_deepsense.py`), compilation to `data/proc/sc<N>.npz` (`build_npz.py`) |
| `code/exp/` | shared code (`common.py`), offline sets (`e1_offline.py`), closed-loop tracking (`e3_online.py`), audited hybrid (`e5_hybrid.py`), radius-cap check (`e5_cap.py`), fixed window radii without audits (`e6_radius.py`), run scripts |
| `code/analysis/` | summaries, statistics (bootstrap, Wilcoxon + Benjamini-Hochberg, Cliff's delta) and figures |
| `results/` | summary JSON files behind the numbers in the manuscript |

## Running

Set `DCN_ROOT` to the repository folder (default: the folder two levels above each script). Then:

```bash
pip install -r requirements.txt
python code/data/fetch_deepsense.py extract 8 9 23 31 32 33 34
python code/data/build_npz.py
bash code/exp/run_e1_v3.sh      # offline sets
bash code/exp/run_v2.sh         # closed-loop tracking
bash code/exp/run_e5.sh         # audited hybrid
bash code/exp/run_e5cap.sh      # radius-cap check
bash code/exp/run_e6.sh         # fixed window radii, no audits
python code/analysis/e1v3_summary.py && python code/analysis/stats_e5.py && python code/analysis/e5cap_summary.py && python code/analysis/e6_summary.py
python code/analysis/figures.py
```

The scripts were written and run on Windows (paths use backslashes); Python 3.14, CPU only. Results are appended as one JSON line per run, so interrupted runs resume.

## License

Code: MIT (see `LICENSE`). Data: see the DeepSense 6G terms.
