# Optional CaDiCaL 3.1.0 Patches

By default, `shaman` builds against **100% unmodified stock CaDiCaL 3.1.0** (`scripts/fetch-deps.sh && make`), which already supports every core 4BP propagator, Quotient-4BP mode, `--ww-v2`, `--w-elim`, `--elim-e2`, `--dual-e2`, `--comp7`, `--ew-adder`, `--gauss-stride2`, `--dir=*`, `--bangbang=*`, `--carry-knife=*`, `--wavefront-mcao=*`, `--seismic-*`, `--nnue*`, `--wc-prior`, `--wc-v2`, and `--daemon-shm`.

## `cadical_automod_v25.patch` (Optional: `--automod-g3m1` & `--sha-carry-phase`)

This optional 438-line patch adds two in-solver CaDiCaL 3.1.0 hooks used in our AutoModSAT fusion experiments:
- **`--automod-g3m1`:** Focused Global EVSIDS + calm-hold + 45% partial restarts inside CaDiCaL's restart/analyze loop.
- **`--sha-carry-phase`:** Uses per-variable SHA-256 structural metadata (`src/automod_v25.hpp`: round index, register role, bit position, carry/diff flags) to prefer shallow carry-diff-0 / deep target phase during CaDiCaL decisions.

### Applying and Building

```bash
# 1. Fetch stock CaDiCaL 3.1.0 if not already fetched
./scripts/fetch-deps.sh

# 2. Apply the optional patch inside third_party/cadical
patch -p1 -d third_party/cadical < patches/cadical_automod_v25.patch

# 3. Rebuild libcadical.a and build shaman with SHAMAN_CADICAL_V25=1
(cd third_party/cadical && ./configure && make -j$(nproc))
make clean && make SHAMAN_CADICAL_V25=1 -j$(nproc)
```

To revert back to stock unmodified CaDiCaL 3.1.0:

```bash
patch -R -p1 -d third_party/cadical < patches/cadical_automod_v25.patch
(cd third_party/cadical && make -j$(nproc))
make clean && make -j$(nproc)
```
