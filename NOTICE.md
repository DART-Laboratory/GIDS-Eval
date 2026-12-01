# Licenses and third-party notices

GIDS-Eval includes adapted code from the detectors it evaluates. Each part
keeps the license below. All paths under `local_runtime/detection_baselines/`
are shortened to `baselines/`.

## 1. Code written for this project: Apache 2.0

Everything in this repository is licensed under the Apache License 2.0
(`LICENSE`), except the parts listed in sections 2 to 4. This covers
`src/gids_eval/`, `gids-lite/`, `configs/`, `EG1/` to `EG9/`, `scripts/`,
`tests/`, `local_runtime/pre_processing/`, and the `run_*.sh` scripts in each detector
folder.

## 2. Third-party code without an upstream license: not covered by this project's license

These folders are adapted from public research code whose repositories carry no
license. Their authors keep the copyright. They are included only so that the
detector comparison in the CCS 2026 paper can be reproduced, and the Apache 2.0
license in `LICENSE` does not apply to them. For any other use, contact the
original authors.

- `baselines/euler/` and `baselines/vgrnn/`: adapted from Euler (I. J. King and
  H. H. Huang, "Euler: Detecting Network Lateral Movement via Scalable Temporal
  Link Prediction"), https://github.com/iHeartGraph/Euler. The VGRNN baseline
  runs inside Euler's experiment code.
- `baselines/pikachu/` (except its `run_*.sh` scripts, `baselines/pikachu/CTDNE/` and
  `baselines/pikachu/lib/`, see sections 3 and 4): adapted from PIKACHU
  (R. Paudel and H. H. Huang, "PIKACHU: Temporal Walk Based Dynamic Graph
  Embedding for Network Anomaly Detection"), https://github.com/rpaudel42/Pikachu.

## 3. Third-party code under the MIT license

Modified copies. The MIT notice of each source follows.

- `baselines/argus/` (all three dataset folders), except the bundled `libauc/`
  folders: adapted from Argus, https://github.com/C0ldstudy/Argus.
- `baselines/argus/*/libauc/`: LibAUC as bundled by Argus,
  https://github.com/Optimization-AI/LibAUC.
- `baselines/pikachu/CTDNE/`: CTDNE as bundled by PIKACHU,
  https://github.com/LogicJake/CTDNE.

### MIT notice for Argus

```text
MIT License

Copyright (c) 2024 Jiacen Xu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### MIT notice for LibAUC

```text
MIT License

Copyright (c) 2023 OptMAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### MIT notice for CTDNE

```text
MIT License

Copyright (c) 2018 Elior Cohen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 4. Third-party code under the Apache License 2.0

- `baselines/anomal/model.py`: adapted from Anomal-E (E. Caville, W. W. Lo,
  S. Layeghy, and M. Portmann), https://github.com/waimorris/Anomal-E, Apache
  2.0. The file was modified to run on the GIDS-Eval datasets.
- `baselines/pikachu/lib/vis-9.1.2/`: vis-network 9.1.2,
  https://github.com/visjs/vis-network, Apache 2.0 (also offered under MIT).
- `baselines/pikachu/lib/tom-select/`: Tom Select, https://github.com/orchidjs/tom-select,
  Apache 2.0, "Copyright (c) contributors".

## 5. ACM badge images

The images in `docs/badges/` are ACM artifact badges. They show the badges the
CCS 2026 artifact received and are not covered by this project's license.
