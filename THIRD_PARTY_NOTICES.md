# Third-Party Notices

BloomField vendors reference implementations of baseline models under `models/*_official/`.
Each retains its original copyright and license; users must comply with the upstream terms.
BloomField's own wrappers (`models/<name>.py`) are under the repository's MIT license.

Unused reference copies (`csdi`, `kcp`, `tnp`, `vnnet`) have been **removed** — they were not part
of the benchmark (`vnnet` is used but its wrapper `models/vnnet.py` is self-contained).

| Vendored model | Upstream | License | Status |
|---|---|---|---|
| `diffrecon_official`    | —                                                     | see `models/diffrecon_official/LICENSE`    | ✅ included |
| `ggnet_official`        | —                                                     | see `models/ggnet_official/LICENSE`        | ✅ included |
| `imputeformer_official` | Nie et al., KDD'24                                    | see `models/imputeformer_official/LICENSE` | ✅ included |
| `perceiver_official`    | lucidrains                                            | see `models/perceiver_official/LICENSE`    | ✅ included |
| `sda_official`          | github.com/francois-rozet/sda                         | MIT (© 2023 F. Rozet)                       | ✅ added |
| `ignnk_official`        | github.com/Kaimaoge/IGNNK                             | **none declared upstream**                  | ⚠️ redistribution unresolved |
| `pristi_official`       | github.com/LMZZML/PriSTI                              | **none declared upstream**                  | ⚠️ redistribution unresolved |
| `mmgn_official`         | github.com/Xihaier/Continuous-Field-Reconstruction-MMGN | **none declared upstream**               | ⚠️ redistribution unresolved |
| `darkfarseer_official`  | Liang et al., AAAI'25 (no public code repo located)   | **unknown**                                 | ⚠️ redistribution unresolved |

Model provenance and citations are in the paper's Model Roster appendix.
