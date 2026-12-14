# Third-Party Licenses & Acknowledgments

`shaman` itself is released under the MIT License (see [LICENSE](LICENSE)).
This file collects the required license notices for vendored reference files as well as
attributions and thanks for fetched (non-vendored) dependencies and inspiring open-source
research projects.

---

## 1. Vendored Third-Party Files

### `tests/ww_ref/` — `cadical-sha256` (MIT License)

`tests/ww_ref/wordwise_propagate.cpp`, `tests/ww_ref/wordwise_propagate.hpp`, and helpers in
`tests/ww_ref/util.hpp` are copied from `nahiyan/cadical-sha256`
(https://github.com/nahiyan/cadical-sha256, commit `7534d9e603c0c0a3152afd71fd10fb201d95f2f3`,
Alamgir, Nejati, and Bright, 2024) solely for differential unit testing (`tests/test_wordwise.cpp`).
`cadical-sha256` is distributed under CaDiCaL's MIT License:

```text
MIT License

Copyright (c) 2016-2021 Armin Biere, Johannes Kepler University Linz, Austria
Copyright (c) 2020-2021 Mathias Fleury, Johannes Kepler University Linz, Austria
Copyright (c) 2020-2021 Nils Froleyks, Johannes Kepler University Linz, Austria
Copyright (c) 2022-2023 Katalin Fazekas, Vienna University of Technology, Austria
Copyright (c) 2021-2023 Armin Biere, University of Freiburg, Germany
Copyright (c) 2021-2023 Mathias Fleury, University of Freiburg, Germany
Copyright (c) 2023 Florian Pollitt, University of Freiburg, Germany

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

---

## 2. Fetched (Non-Vendored) Dependencies

These projects are **not vendored** in this repository; `scripts/fetch-deps.sh` and Cargo fetch
them at build time:

- **CaDiCaL 3.1.0** (https://github.com/arminbiere/cadical) — MIT License, Armin Biere,
  Mathias Fleury, Nils Froleyks, Katalin Fazekas, Florian Pollitt, Tobias Faller.
  Provides the SAT solver and IPASIR-UP external propagator interface linked by both `shaman`
  and `trail-rs`.
- **Saeed Nejati's SHA-256 Collision Encoder** (https://github.com/nahiyan/cryptanalysis,
  `encoders/nejati-collision`, commit `e4a7c99`) — optionally fetched by `WITH_ENCODER=1`
  for `tools/pairspec.py` / `tools/shamagic.py`.
- **`espresso-logic`** (https://github.com/classabbyamp/espresso-logic, commit `8526513`, MIT
  License re-host of UC Berkeley Espresso 2.3) — optionally fetched by `WITH_ENCODER=1`.
- **`sha256-data`** (https://github.com/nahiyan/sha256-data, commit `c216a42`) — optionally
  fetched by `WITH_DATA=1`; source of the published 20-step semi-free-start SHA-256 test
  witness in `tests/data/sfs20_seed1.json`.
- **Rust crates (`trail-rs`)**: `serde` and `serde_json` (dual-licensed MIT / Apache-2.0,
  fetched by Cargo).

---

## 3. Research Foundations & Architectural Acknowledgments

No code from the following projects is vendored here, and we gratefully acknowledge their
foundational research and architectural inspiration:

- **Christophe De Cannière & Christian Rechberger** (*Finding SHA-1 Characteristics: General
  Results and Applications*, ASIACRYPT 2006) — generalized bit conditions (4-bit pair domains).
- **Florian Mendel, Tomislav Nad & Martin Schlaeffer** (ASIACRYPT 2011 / EUROCRYPT 2013) —
  alternative `T`-eliminated SHA-256 description and local-collision differential propagation.
- **Nahiyan Alamgir, Saeed Nejati & Curtis Bright** (*Programmatic SAT for SHA-256*, 2024,
  `cadical-sha256`) — word-wise modular-difference decision heuristics.
- **Zhi Li, Fukang Liu & Gaoli Wang** (EUROCRYPT 2024, ePrint 2024/349, `Peace9911/sha_2_attack`)
  and **Zhang et al.** (`Zhang-SDU/AutoSHA2Collision`) — signed-difference STP `.cvc` models
  read natively by `trail-rs`.
- **Helger Lipmaa & Shiho Moriai** (*Efficient Algorithms for Computing Differential Properties
  of Addition*, FSE 2001) — exact `xdp+` differential addition criteria (`blake3/`).
- **Jack O'Connor, Jean-Philippe Aumasson, Samuel Neves & Zooko Wilcox-O'Hearn** (*BLAKE3:
  One Function, Fast Everywhere*, 2020) — official BLAKE3 specification and public test vectors
  verified in `blake3/blake3_ref.py`.
- **Olivier Bailleux & Yacine Boufkhad** (CP 2003) — totalizer cardinality encodings (`trail-rs`, `blake3/`).
- **Carsten Sinz** (CP 2005) — sequential counter cardinality encodings (`tools/pairspec.py`).
- **NVIDIA Flare / Hyperflare** (`NVIDIA/hyperflare-inference`, `local-inference-lab/hyperflare-recipes`) —
  architectural inspiration for zero-Python Rust/CUDA orchestration, L2-aware buffer sizing,
  and persistent GPU/CPU co-design in our GPU exploration work (no Flare code is included in
  this repository).
