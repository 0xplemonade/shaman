# `keccak/` — SHA-3 / Keccak-f[1600] IPASIR-UP Differential Trail Solvers

Unlike SHA-256 and BLAKE3 (which are ARX ciphers with 32-bit modular carry chains), **SHA-3 / Keccak** has zero modular additions — its nonlinearity comes entirely from the 5-bit $\chi_5$ S-box (`a[x] ^ ((~a[x+1]) & a[x+2])`) interleaved with the linear layer $L = \pi \circ \rho \circ \theta$.

`keccak/` implements dedicated **CaDiCaL 3.1.0 + IPASIR-UP** external propagators for Keccak-$f[1600]$ differential and internal-differential trail search that eliminate bulky cardinality-counter CNF encodings entirely!

## Components

- **`keccak_shaman.cpp`**: CaDiCaL 3.1.0 + IPASIR-UP **Keccak-$f[1600]$ differential trail solver** tracking exact monotone lower bounds on `w1_min(alpha_2)`, per-round $\chi_5$ weights `w_r`, total trail weight, active rows, odd column parities, and Hamming weights inside an `ExternalPropagator` with $O(1)$ trail undo, minimal learned conflict clauses, and tight slack-boundary unit propagation.
- **`keccak_intdiff_shaman.cpp`**: CaDiCaL 3.1.0 + IPASIR-UP **Period-32 internal-differential trail solver** for 6-round SHA3-256 ($\Delta(S) = S[\text{lo32}] \oplus S[\text{hi32}] \in \{0,1\}^{800}$, exploiting $\Delta(L_{64}(S)) = L_{32}(\Delta(S))$ and exact 800-bit $\chi_5$ DDT).
- **`keccak_ref.c` & `keccak_ref.py`**: Bit-exact standalone Keccak-$f[1600]$ / SHA3-256 (`R = 1..24`) reference implementation, exact $L^{-1}$ inverter, and full 5-bit $\chi_5$ DDT self-test (verified against Python `hashlib.sha3_256`).

## Build & Quick Start

```bash
# Requires CaDiCaL 3.1.0 built in ../third_party/cadical (via ../scripts/fetch-deps.sh)
make -C keccak -j"$(nproc)"
make -C keccak test
```

### Example: Find a 3-Round Keccak-$f[1600]$ Differential Trail

```bash
keccak/build/keccak_shaman --r-trail 3 --w1-max 16 --w-tot-max 40 --timeout 30 --seed 1 --out /tmp/k3.json
```

> **Cross-Checking & Formal Proofs:** Always independently verify concrete SHA3-256 collisions against `keccak/keccak_ref.py` / `hashlib.sha3_256` and see our machine-checked Lean 4 formalization of $\chi_5$ derivative linearization (`Chi5DerivativeLinearization.lean`) in [`0xplemonade/hash-collision-frontier`](https://github.com/0xplemonade/hash-collision-frontier) and standalone 5-round / 6-round SHA3-256 algebraic collision solvers in [`0xplemonade/hash-collision-solvers`](https://github.com/0xplemonade/hash-collision-solvers).
