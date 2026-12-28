# Optional CaDiCaL 3.1.1 Patches

By default, `shaman` builds against **100% unmodified stock CaDiCaL 3.1.1** (`scripts/fetch-deps.sh && make`), which already supports every core 4BP propagator, Quotient-4BP mode, `--ww-v2`, `--w-elim`, `--elim-e2`, `--dual-e2`, `--comp7`, `--ew-adder`, `--gauss-stride2`, `--dir=*`, `--bangbang=*`, `--carry-knife=*`, `--wavefront-mcao=*`, `--seismic-*`, `--nnue*`, `--wc-prior`, `--wc-v2`, `--strict-set`, and `--daemon-shm`.

## `cadical_automod_v25.patch` (Optional: `--automod-g3m1` & `--sha-carry-phase`)

This optional 449-line patch adds two in-solver CaDiCaL 3.1.1 hooks used in our AutoModSAT fusion experiments:
- **`--automod-g3m1`:** Focused Global EVSIDS + calm-hold + 45% partial restarts inside CaDiCaL's restart/analyze loop.
- **`--sha-carry-phase`:** Uses per-variable SHA-256 structural metadata (`src/automod_v25.hpp`: round index, register role, bit position, carry/diff flags) to prefer shallow carry-diff-0 / deep target phase during CaDiCaL decisions.

### Applying and Building

```bash
# 1. Fetch stock CaDiCaL 3.1.1 if not already fetched
./scripts/fetch-deps.sh

# 2. Apply the optional patch inside third_party/cadical
patch -p1 -d third_party/cadical < patches/cadical_automod_v25.patch

# 3. Rebuild libcadical.a and build shaman with SHAMAN_CADICAL_V25=1
(cd third_party/cadical && ./configure && make -j$(nproc))
make clean && make SHAMAN_CADICAL_V25=1 -j$(nproc)
```

To revert back to stock unmodified CaDiCaL 3.1.1:

```bash
patch -R -p1 -d third_party/cadical < patches/cadical_automod_v25.patch
(cd third_party/cadical && make -j$(nproc))
make clean && make -j$(nproc)
```

## `cadical_ext_reason_fast.patch` (Optional: `C3` Fast External Reasons)

This optional 150-line patch modifies 4 files in CaDiCaL 3.1.1 (`src/options.hpp`, `src/clause.cpp`, `src/minimize.cpp`, `src/shrink.cpp`) with **zero `src/cadical.hpp` changes**, preserves CaDiCaL 3.1.1's `before < stats.enlarge` pointer-refresh UAF fix across `learn_external_reason_clause`, and is **100% disjoint** from `cadical_automod_v25.patch` (both compose cleanly in either order to byte-identical source trees):
- **`C3a` (`src/clause.cpp`):** Zero-allocation `O(1)` `gtab[lvl]` glue computation for external clauses (bit-exact, always active when patched).
- **`C3b` (`extreasontier3=K`, default `0`):** Floors glue to `min(size - 1, max(tier1, tier2) + 1)` for forgettable external reasons with `size > K`. The `fast`, `prop`, and `focused` presets pass `extreasontier3=8` best-effort (`(void) S->set(...)`), so unpatched stock CaDiCaL 3.1.1 ignores it cleanly.
- **`C3c` (`extminreasons=0|1`, default `1`):** Optionally skips external-reason materialization during clause minimize/shrink when set to `0` (keep default `1`: setting `0` increased learned-clause bloat and conflicts in A/B sweeps).

### Applying and Building

```bash
# Apply automatically during fetch (idempotent):
WITH_EXTFAST=1 ./scripts/fetch-deps.sh

# Or apply both optional patches together in either order:
WITH_V25=1 WITH_EXTFAST=1 ./scripts/fetch-deps.sh

# Or apply manually against an existing third_party/cadical checkout:
patch -p1 -d third_party/cadical < patches/cadical_ext_reason_fast.patch
(cd third_party/cadical && ./configure && make -j$(nproc))
make clean && make -j$(nproc)
```

To revert back to stock unmodified CaDiCaL 3.1.1:

```bash
patch -R -p1 -d third_party/cadical < patches/cadical_ext_reason_fast.patch
(cd third_party/cadical && make -j$(nproc))
make clean && make -j$(nproc)
```
