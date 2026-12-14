/-!
Pure-kernel Lean 4 formalization of the 40-round SHA-256 (`r40-003`) Quotient Theorem,
96-bit Gauge Bijection, Exact `σ₁` Invertibility, Eliminated Stride-9 / 3-Step / Dual-E / Elim-E2
Propagator Identities, `S037a` Zero-A-Spine Collapse Laws, and Universal 10-Round 3-Bit Obstruction.

Every theorem is proved directly by the Lean 4 kernel:
  - Zero `sorry` / `admit`
  - Zero `bv_decide`
  - Zero `native_decide`
  - Only standard axioms (`propext`, `Quot.sound` or none).
-/

namespace HashFrontier.Sha256R40

-- ============================================================================
-- Section 0: Abelian-Group BitVec Helpers (All Widths `w`)
-- ============================================================================

private theorem bv_sub_eq {w : Nat} (x y : BitVec w) : x - y = x + (-y) :=
  BitVec.sub_eq_add_neg x y

private theorem bv_neg_add {w : Nat} (x y : BitVec w) : -(x + y) = (-x) + (-y) := by
  rw [BitVec.neg_add, BitVec.sub_eq_add_neg]

private theorem bv_add_neg_self {w : Nat} (x : BitVec w) : x + (-x) = 0#w := by
  rw [← BitVec.sub_eq_add_neg, BitVec.sub_self]

private theorem bv_neg_add_self {w : Nat} (x : BitVec w) : (-x) + x = 0#w := by
  rw [BitVec.add_comm, bv_add_neg_self]

private theorem bv_add_sub_cancel {w : Nat} (x y : BitVec w) : x + y - y = x := by
  rw [bv_sub_eq, BitVec.add_assoc, bv_add_neg_self, BitVec.add_zero]

private theorem bv_sub_add_cancel {w : Nat} (x y : BitVec w) : x - y + y = x := by
  rw [bv_sub_eq, BitVec.add_assoc, bv_neg_add_self, BitVec.add_zero]

private theorem bv_eq_of_sub_eq_zero {w : Nat} {x y : BitVec w} (h : x - y = 0#w) : x = y := by
  have h1 : x = (x - y) + y := (bv_sub_add_cancel x y).symm
  rw [h1, h, BitVec.zero_add]

private theorem bv_sub_eq_zero_of_eq {w : Nat} {x y : BitVec w} (h : x = y) : x - y = 0#w := by
  subst h; exact BitVec.sub_self x

private theorem bv_sub_sub_cancel {w : Nat} (x y z : BitVec w) :
    (x + y) - (z + y) = x - z := by
  simp only [bv_sub_eq, bv_neg_add]
  have h1 : x + y + (-z + -y) = (x + -z) + (y + -y) := by ac_rfl
  rw [h1, bv_add_neg_self, BitVec.add_zero]

-- ============================================================================
-- Section 1: Exact Invertibility of FIPS-180-4 SHA-256 `σ₁ : BitVec 32 → BitVec 32`
-- ============================================================================

/-- FIPS-180-4 SHA-256 message-schedule `σ₀(x) = ROTR⁷(x) ⊕ ROTR¹⁸(x) ⊕ SHR³(x)`. -/
def sha256_s0 (x : BitVec 32) : BitVec 32 :=
  x.rotateRight 7 ^^^ x.rotateRight 18 ^^^ (x >>> 3)

/-- FIPS-180-4 SHA-256 message-schedule `σ₁(x) = ROTR¹⁷(x) ⊕ ROTR¹⁹(x) ⊕ SHR¹⁰(x)`. -/
def sha256_s1 (x : BitVec 32) : BitVec 32 :=
  x.rotateRight 17 ^^^ x.rotateRight 19 ^^^ (x >>> 10)

/-- Exact 32 columns of `σ₁⁻¹` over `GF(2)³²`, where column `j` equals `σ₁⁻¹(1 <<< j)`. -/
def s1InvCol : Nat → BitVec 32
  | 0  => 0x2ccfffed#32 | 1  => 0x75500037#32 | 2  => 0xeaa0006e#32 | 3  => 0x589d5570#32
  | 4  => 0xb13aaae0#32 | 5  => 0xc367ff81#32 | 6  => 0x27dd5543#32 | 7  => 0x4fbaaa86#32
  | 8  => 0xb3baaae1#32 | 9  => 0xc667ff83#32 | 10 => 0x2ddd5547#32 | 11 => 0x5bbaaa8e#32
  | 12 => 0x9bbaaaf1#32 | 13 => 0x9667ffa3#32 | 14 => 0x8ddd5507#32 | 15 => 0x9667ffa2#32
  | 16 => 0x8ddd5505#32 | 17 => 0x9667ffa6#32 | 18 => 0x8ddd550d#32 | 19 => 0x9667ffb6#32
  | 20 => 0x8ddd552d#32 | 21 => 0x9667fff6#32 | 22 => 0x8ddd55ad#32 | 23 => 0x9667fef6#32
  | 24 => 0x8ddd57ad#32 | 25 => 0xbaa8051b#32 | 26 => 0xf88d5f9a#32 | 27 => 0x50081575#32
  | 28 => 0xa0102aea#32 | 29 => 0xe132ff95#32 | 30 => 0x6377556b#32 | 31 => 0xc6eeaad6#32
  | _  => 0#32

/-- XOR-linear combination of column vectors `col j` selected by bits `0..n-1` of `x`. -/
def xorLin (col : Nat → BitVec 32) : Nat → BitVec 32 → BitVec 32
  | 0, _ => 0#32
  | n + 1, x => xorLin col n x ^^^ (if x.getLsbD n then col n else 0#32)

/-- Exact GF(2) inverse `σ₁⁻¹ : BitVec 32 → BitVec 32`. -/
def sha256_s1_inv (y : BitVec 32) : BitVec 32 :=
  xorLin s1InvCol 32 y

private theorem xorLin_xor (col : Nat → BitVec 32) :
    ∀ n (a b : BitVec 32), xorLin col n (a ^^^ b) = xorLin col n a ^^^ xorLin col n b
  | 0, _, _ => by simp [xorLin]
  | n + 1, a, b => by
    simp only [xorLin, BitVec.getLsbD_xor, xorLin_xor col n a b]
    cases a.getLsbD n <;> cases b.getLsbD n <;> simp
    · ac_rfl
    · ac_rfl
    · have h1 : (xorLin col n a ^^^ col n) ^^^ (xorLin col n b ^^^ col n) =
          (xorLin col n a ^^^ xorLin col n b) ^^^ (col n ^^^ col n) := by ac_rfl
      rw [h1, BitVec.xor_self, BitVec.xor_zero]

private theorem xorLin_basis_step (n : Nat) (x : BitVec 32) :
    ∀ j, j < 32 →
      (xorLin (fun k => 1#32 <<< k) n x).getLsbD j = (decide (j < n) && x.getLsbD j) := by
  induction n with
  | zero =>
    intro j _; simp [xorLin]
  | succ n ih =>
    intro j hj
    simp only [xorLin, BitVec.getLsbD_xor, ih j hj]
    by_cases hjn : j = n
    · subst hjn
      cases hx : x.getLsbD j <;> simp [hj]
    · have hiff : decide (j < n + 1) = decide (j < n) := by
        by_cases hlt : j < n
        · have : j < n + 1 := by omega
          simp [hlt, this]
        · have : ¬ j < n + 1 := by omega
          simp [hlt, this]
      have hbit : (if x.getLsbD n = true then 1#32 <<< n else 0#32).getLsbD j = false := by
        cases x.getLsbD n
        · simp
        · simp only [ite_true, BitVec.getLsbD_shiftLeft, hj, decide_true, Bool.true_and]
          by_cases hge : n ≤ j
          · have hgt : j - n ≠ 0 := by omega
            have h1 : (1#32).getLsbD (j - n) = false := by
              rw [BitVec.getLsbD_one]
              exact decide_eq_false hgt
            simp [h1]
          · simp [hge]
      rw [hbit, Bool.xor_false, hiff]

private theorem bitvec32_basis_decomp (x : BitVec 32) :
    xorLin (fun k => 1#32 <<< k) 32 x = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  rw [xorLin_basis_step 32 x j hj]
  simp [hj]

private theorem lin_map_xorLin (f : BitVec 32 → BitVec 32)
    (h0 : f 0#32 = 0#32) (hxor : ∀ a b, f (a ^^^ b) = f a ^^^ f b)
    (col : Nat → BitVec 32) :
    ∀ n (x : BitVec 32), f (xorLin col n x) = xorLin (fun k => f (col k)) n x
  | 0, _ => by simp [xorLin, h0]
  | n + 1, x => by
    simp only [xorLin, hxor, lin_map_xorLin f h0 hxor col n x]
    cases x.getLsbD n <;> simp [h0]

private theorem xorLin_congr (c1 c2 : Nat → BitVec 32) :
    ∀ n, (∀ k, k < n → c1 k = c2 k) → ∀ x, xorLin c1 n x = xorLin c2 n x
  | 0, _, _ => rfl
  | n + 1, h, x => by
    simp only [xorLin, xorLin_congr c1 c2 n (fun k hk => h k (by omega)) x, h n (by omega)]

private theorem lin_eq_id_of_basis (f : BitVec 32 → BitVec 32)
    (h0 : f 0#32 = 0#32) (hxor : ∀ a b, f (a ^^^ b) = f a ^^^ f b)
    (hbasis : ∀ k, k < 32 → f (1#32 <<< k) = 1#32 <<< k) :
    ∀ x : BitVec 32, f x = x := by
  intro x
  calc
    f x = f (xorLin (fun k => 1#32 <<< k) 32 x) := by rw [bitvec32_basis_decomp]
    _   = xorLin (fun k => f (1#32 <<< k)) 32 x := lin_map_xorLin f h0 hxor _ 32 x
    _   = xorLin (fun k => 1#32 <<< k) 32 x := xorLin_congr _ _ 32 hbasis x
    _   = x := bitvec32_basis_decomp x

private theorem sha256_s1_zero : sha256_s1 0#32 = 0#32 := rfl

private theorem rotateRight_xor_32 (a b : BitVec 32) (n : Nat) :
    (a ^^^ b).rotateRight n = a.rotateRight n ^^^ b.rotateRight n := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_rotateRight, hi, decide_true, Bool.true_and]
  split <;> simp

private theorem ushiftRight_xor_32 (a b : BitVec 32) (n : Nat) :
    (a ^^^ b) >>> n = (a >>> n) ^^^ (b >>> n) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight]

private theorem sha256_s1_xor (a b : BitVec 32) :
    sha256_s1 (a ^^^ b) = sha256_s1 a ^^^ sha256_s1 b := by
  dsimp only [sha256_s1]
  rw [rotateRight_xor_32, rotateRight_xor_32, ushiftRight_xor_32]
  ac_rfl

private theorem sha256_s1_inv_zero : sha256_s1_inv 0#32 = 0#32 := rfl

private theorem sha256_s1_inv_xor (a b : BitVec 32) :
    sha256_s1_inv (a ^^^ b) = sha256_s1_inv a ^^^ sha256_s1_inv b :=
  xorLin_xor s1InvCol 32 a b

private theorem s1_inv_left_basis : ∀ k, k < 32 → sha256_s1_inv (sha256_s1 (1#32 <<< k)) = 1#32 <<< k := by
  intro k hk
  match k with
  | 0  => rfl | 1  => rfl | 2  => rfl | 3  => rfl | 4  => rfl | 5  => rfl | 6  => rfl | 7  => rfl
  | 8  => rfl | 9  => rfl | 10 => rfl | 11 => rfl | 12 => rfl | 13 => rfl | 14 => rfl | 15 => rfl
  | 16 => rfl | 17 => rfl | 18 => rfl | 19 => rfl | 20 => rfl | 21 => rfl | 22 => rfl | 23 => rfl
  | 24 => rfl | 25 => rfl | 26 => rfl | 27 => rfl | 28 => rfl | 29 => rfl | 30 => rfl | 31 => rfl
  | n + 32 => omega

private theorem s1_inv_right_basis : ∀ k, k < 32 → sha256_s1 (sha256_s1_inv (1#32 <<< k)) = 1#32 <<< k := by
  intro k hk
  match k with
  | 0  => rfl | 1  => rfl | 2  => rfl | 3  => rfl | 4  => rfl | 5  => rfl | 6  => rfl | 7  => rfl
  | 8  => rfl | 9  => rfl | 10 => rfl | 11 => rfl | 12 => rfl | 13 => rfl | 14 => rfl | 15 => rfl
  | 16 => rfl | 17 => rfl | 18 => rfl | 19 => rfl | 20 => rfl | 21 => rfl | 22 => rfl | 23 => rfl
  | 24 => rfl | 25 => rfl | 26 => rfl | 27 => rfl | 28 => rfl | 29 => rfl | 30 => rfl | 31 => rfl
  | n + 32 => omega

/-- **Theorem 1a (Exact Left Inverse of SHA-256 `σ₁` over ALL `2³²` words):**
    `sha256_s1_inv (sha256_s1 x) = x` for every `x : BitVec 32`. -/
theorem sha256_s1_inv_left (x : BitVec 32) : sha256_s1_inv (sha256_s1 x) = x :=
  lin_eq_id_of_basis (fun z => sha256_s1_inv (sha256_s1 z))
    (by rw [sha256_s1_zero, sha256_s1_inv_zero])
    (fun a b => by rw [sha256_s1_xor, sha256_s1_inv_xor])
    s1_inv_left_basis x

/-- **Theorem 1b (Exact Right Inverse of SHA-256 `σ₁` over ALL `2³²` words):**
    `sha256_s1 (sha256_s1_inv y) = y` for every `y : BitVec 32`. -/
theorem sha256_s1_inv_right (y : BitVec 32) : sha256_s1 (sha256_s1_inv y) = y :=
  lin_eq_id_of_basis (fun z => sha256_s1 (sha256_s1_inv z))
    (by rw [sha256_s1_inv_zero, sha256_s1_zero])
    (fun a b => by rw [sha256_s1_inv_xor, sha256_s1_xor])
    s1_inv_right_basis y

/-- **Theorem 1c (Exact Bijectivity of SHA-256 `σ₁`):**
    For every target `y : BitVec 32`, there exists a UNIQUE `x : BitVec 32` with `sha256_s1 x = y`. -/
theorem sha256_s1_bijective (y : BitVec 32) :
    (∃ x : BitVec 32, sha256_s1 x = y) ∧
    (∀ x₁ x₂ : BitVec 32, sha256_s1 x₁ = y → sha256_s1 x₂ = y → x₁ = x₂) := by
  refine ⟨⟨sha256_s1_inv y, sha256_s1_inv_right y⟩, fun x₁ x₂ h1 h2 => ?_⟩
  have e1 := congrArg sha256_s1_inv h1
  have e2 := congrArg sha256_s1_inv h2
  rw [sha256_s1_inv_left] at e1 e2
  rw [e1, e2]

-- ============================================================================
-- Section 2: `r40-003` 40-Round Message Schedule Quotient & 96-Bit Gauge Bijection
-- ============================================================================

/-- Generic `w`-bit SHA-2 message-schedule recurrence step:
    `W[t] = s1(W[t-2]) + W[t-7] + s0(W[t-15]) + W[t-16]`. -/
def wStep {w : Nat} (s0 s1 : BitVec w → BitVec w)
    (w16 w15 w7 w2 : BitVec w) : BitVec w :=
  s1 w2 + w7 + s0 w15 + w16

/-- Exact inverse step recovering `W[t-16]` from `(W[t], W[t-15], W[t-7], W[t-2])`. -/
def wBack {w : Nat} (s0 s1 : BitVec w → BitVec w)
    (wt w15 w7 w2 : BitVec w) : BitVec w :=
  wt - s1 w2 - w7 - s0 w15

/-- **Theorem 2a (All-Width Message-Schedule Forward/Backward Step Bijection):** -/
theorem wStep_wBack_right {w : Nat} (s0 s1 : BitVec w → BitVec w)
    (wt w15 w7 w2 : BitVec w) :
    wStep s0 s1 (wBack s0 s1 wt w15 w7 w2) w15 w7 w2 = wt := by
  dsimp only [wStep, wBack]
  simp only [bv_sub_eq]
  have h1 : s1 w2 + w7 + s0 w15 + (wt + -s1 w2 + -w7 + -s0 w15) =
      wt + (s1 w2 + -s1 w2) + (w7 + -w7) + (s0 w15 + -s0 w15) := by ac_rfl
  rw [h1, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
      BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]

theorem wStep_wBack_left {w : Nat} (s0 s1 : BitVec w → BitVec w)
    (w16 w15 w7 w2 : BitVec w) :
    wBack s0 s1 (wStep s0 s1 w16 w15 w7 w2) w15 w7 w2 = w16 := by
  dsimp only [wStep, wBack]
  simp only [bv_sub_eq]
  have h1 : s1 w2 + w7 + s0 w15 + w16 + -s1 w2 + -w7 + -s0 w15 =
      w16 + (s1 w2 + -s1 w2) + (w7 + -w7) + (s0 w15 + -s0 w15) := by ac_rfl
  rw [h1, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
      BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]

/-- Exact 11-word `r40-003` Quotient Schedule Core (active support `{9..14, 17..19, 25, 28}`
    plus common `W[15], W[16]`), parameterized over arbitrary word width `w` and arbitrary `s0, s1`. -/
structure R40_003_Core (w : Nat) (s0 s1 : BitVec w → BitVec w) where
  wL : Nat → BitVec w
  wR : Nat → BitVec w
  eq15 : wL 15 = wR 15
  eq16 : wL 16 = wR 16
  h16 : (wL 9 - wR 9) + (s1 (wL 14) - s1 (wR 14)) = 0#w
  h17 : (wL 17 - wR 17) - (wL 10 - wR 10) = 0#w
  h18 : (wL 18 - wR 18) - (wL 11 - wR 11) = 0#w
  h19 : (wL 19 - wR 19) - (s1 (wL 17) - s1 (wR 17)) - (wL 12 - wR 12) = 0#w
  h20 : (s1 (wL 18) - s1 (wR 18)) + (wL 13 - wR 13) = 0#w
  h21 : (s1 (wL 19) - s1 (wR 19)) + (wL 14 - wR 14) = 0#w
  h24 : (wL 17 - wR 17) + (s0 (wL 9) - s0 (wR 9)) = 0#w
  h25 : (wL 25 - wR 25) = (wL 18 - wR 18) + (s0 (wL 10) - s0 (wR 10)) + (wL 9 - wR 9)
  h26 : (wL 19 - wR 19) + (s0 (wL 11) - s0 (wR 11)) + (wL 10 - wR 10) = 0#w
  h27 : (s1 (wL 25) - s1 (wR 25)) + (s0 (wL 12) - s0 (wR 12)) + (wL 11 - wR 11) = 0#w
  h28 : (wL 28 - wR 28) = (s0 (wL 13) - s0 (wR 13)) + (wL 12 - wR 12)
  h29 : (s0 (wL 14) - s0 (wR 14)) + (wL 13 - wR 13) = 0#w
  h32 : (wL 25 - wR 25) + (s0 (wL 17) - s0 (wR 17)) = 0#w
  h33 : (s0 (wL 18) - s0 (wR 18)) + (wL 17 - wR 17) = 0#w
  h34 : (s0 (wL 19) - s0 (wR 19)) + (wL 18 - wR 18) = 0#w
  h35 : (wL 28 - wR 28) + (wL 19 - wR 19) = 0#w

private theorem eq_sub_of_diff_eq {w : Nat} {aL aR bL bR : BitVec w}
    (h : aL - aR = bL - bR) : aL - bL = aR - bR := by
  apply bv_eq_of_sub_eq_zero
  simp only [bv_sub_eq, bv_neg_add, BitVec.neg_neg] at h ⊢
  have h1 : (aL + -bL) + (-aR + bR) = (aL + -aR) + -(bL + -bR) := by
    rw [bv_neg_add, BitVec.neg_neg]; ac_rfl
  rw [h1, h, bv_add_neg_self]

private theorem eq_add_of_diff_sum_zero {w : Nat} {aL aR bL bR : BitVec w}
    (h : (aL - aR) + (bL - bR) = 0#w) : aL + bL = aR + bR := by
  apply bv_eq_of_sub_eq_zero
  simp only [bv_sub_eq, bv_neg_add] at h ⊢
  have h1 : aL + bL + (-aR + -bR) = (aL + -aR) + (bL + -bR) := by ac_rfl
  rw [h1, h]

private theorem eq_add3_of_diff_sum_zero {w : Nat} {aL aR bL bR cL cR : BitVec w}
    (h : (aL - aR) + (bL - bR) + (cL - cR) = 0#w) : aL + bL + cL = aR + bR + cR := by
  apply bv_eq_of_sub_eq_zero
  simp only [bv_sub_eq, bv_neg_add] at h ⊢
  have h1 : aL + bL + cL + (-aR + -bR + -cR) = (aL + -aR) + (bL + -bR) + (cL + -cR) := by ac_rfl
  rw [h1, h]

/-- **Theorem 2b (Exact Stride-9 `'z'` and 3-Step `'q'` Eliminator Identities on `r40-003`, All Widths):**
    Proves the four eliminated modular-difference schedule identities used by `shaman --w-elim`
    and the Quotient-11R encoder directly from `R40_003_Core`:
      1. `Δs0(W[14]) = Δs1(W[18])`
      2. `Δs0(W[9])  = Δs0(W[18])`
      3. `Δs1(W[17]) - Δs0(W[13]) = ΔW[19] + ΔW[19]`
      4. `Δs0(W[11]) - Δs0(W[18]) = -ΔW[19]`. -/
theorem r40_003_stride9_and_q_eliminators {w : Nat} {s0 s1 : BitVec w → BitVec w}
    (C : R40_003_Core w s0 s1) :
    (s0 (C.wL 14) - s0 (C.wR 14) = s1 (C.wL 18) - s1 (C.wR 18)) ∧
    (s0 (C.wL 9) - s0 (C.wR 9) = s0 (C.wL 18) - s0 (C.wR 18)) ∧
    ((s1 (C.wL 17) - s1 (C.wR 17)) - (s0 (C.wL 13) - s0 (C.wR 13)) =
      (C.wL 19 - C.wR 19) + (C.wL 19 - C.wR 19)) ∧
    ((s0 (C.wL 11) - s0 (C.wR 11)) - (s0 (C.wL 18) - s0 (C.wR 18)) =
      -(C.wL 19 - C.wR 19)) := by
  have hz1 : s0 (C.wL 14) - s0 (C.wR 14) = s1 (C.wL 18) - s1 (C.wR 18) := by
    apply bv_eq_of_sub_eq_zero
    have h : ((s0 (C.wL 14) - s0 (C.wR 14)) + (C.wL 13 - C.wR 13)) -
             ((s1 (C.wL 18) - s1 (C.wR 18)) + (C.wL 13 - C.wR 13)) = 0#w := by
      rw [C.h29, C.h20, BitVec.sub_self]
    rw [bv_sub_sub_cancel] at h
    exact h
  have hz2 : s0 (C.wL 9) - s0 (C.wR 9) = s0 (C.wL 18) - s0 (C.wR 18) := by
    apply bv_eq_of_sub_eq_zero
    have h24' : (s0 (C.wL 9) - s0 (C.wR 9)) + (C.wL 17 - C.wR 17) = 0#w := by
      rw [BitVec.add_comm]; exact C.h24
    have h : ((s0 (C.wL 9) - s0 (C.wR 9)) + (C.wL 17 - C.wR 17)) -
             ((s0 (C.wL 18) - s0 (C.wR 18)) + (C.wL 17 - C.wR 17)) = 0#w := by
      rw [h24', C.h33, BitVec.sub_self]
    rw [bv_sub_sub_cancel] at h
    exact h
  have hz3 : (s1 (C.wL 17) - s1 (C.wR 17)) - (s0 (C.wL 13) - s0 (C.wR 13)) =
      (C.wL 19 - C.wR 19) + (C.wL 19 - C.wR 19) := by
    have hd19 := C.h19
    have hd28 := C.h28
    have hd35 := C.h35
    rw [hd28] at hd35
    apply bv_eq_of_sub_eq_zero
    have hcomb : ((s1 (C.wL 17) - s1 (C.wR 17)) - (s0 (C.wL 13) - s0 (C.wR 13))) -
        ((C.wL 19 - C.wR 19) + (C.wL 19 - C.wR 19)) =
        -((C.wL 19 - C.wR 19) - (s1 (C.wL 17) - s1 (C.wR 17)) - (C.wL 12 - C.wR 12)) -
        (((s0 (C.wL 13) - s0 (C.wR 13)) + (C.wL 12 - C.wR 12)) + (C.wL 19 - C.wR 19)) := by
      simp only [bv_sub_eq, bv_neg_add, BitVec.neg_neg]
      have hcan : (C.wL 12 + -C.wL 12) + (C.wR 12 + -C.wR 12) = 0#w := by
        rw [bv_add_neg_self, bv_add_neg_self, BitVec.add_zero]
      calc
        s1 (C.wL 17) + -s1 (C.wR 17) + (-s0 (C.wL 13) + s0 (C.wR 13)) +
            (-C.wL 19 + C.wR 19 + (-C.wL 19 + C.wR 19))
          = s1 (C.wL 17) + -s1 (C.wR 17) + (-s0 (C.wL 13) + s0 (C.wR 13)) +
            (-C.wL 19 + C.wR 19 + (-C.wL 19 + C.wR 19)) +
            ((C.wL 12 + -C.wL 12) + (C.wR 12 + -C.wR 12)) := by rw [hcan, BitVec.add_zero]
        _ = (-C.wL 19 + C.wR 19 + (s1 (C.wL 17) + -s1 (C.wR 17)) + (C.wL 12 + -C.wR 12)) +
            ((-s0 (C.wL 13) + s0 (C.wR 13) + (-C.wL 12 + C.wR 12)) + (-C.wL 19 + C.wR 19)) := by ac_rfl
    rw [hcomb, hd19, hd35]; simp
  have hq : (s0 (C.wL 11) - s0 (C.wR 11)) - (s0 (C.wL 18) - s0 (C.wR 18)) =
      -(C.wL 19 - C.wR 19) := by
    have hd10 : C.wL 17 - C.wR 17 = C.wL 10 - C.wR 10 := bv_eq_of_sub_eq_zero C.h17
    have h33' : (s0 (C.wL 18) - s0 (C.wR 18)) + (C.wL 10 - C.wR 10) = 0#w := by
      rw [← hd10]; exact C.h33
    apply bv_eq_of_sub_eq_zero
    have hcomb : ((s0 (C.wL 11) - s0 (C.wR 11)) - (s0 (C.wL 18) - s0 (C.wR 18))) -
        (-(C.wL 19 - C.wR 19)) =
        ((C.wL 19 - C.wR 19) + (s0 (C.wL 11) - s0 (C.wR 11)) + (C.wL 10 - C.wR 10)) -
        ((s0 (C.wL 18) - s0 (C.wR 18)) + (C.wL 10 - C.wR 10)) := by
      simp only [bv_sub_eq, bv_neg_add, BitVec.neg_neg]
      have hcan : (C.wL 10 + -C.wL 10) + (C.wR 10 + -C.wR 10) = 0#w := by
        rw [bv_add_neg_self, bv_add_neg_self, BitVec.add_zero]
      calc
        s0 (C.wL 11) + -s0 (C.wR 11) + (-s0 (C.wL 18) + s0 (C.wR 18)) + (C.wL 19 + -C.wR 19)
          = s0 (C.wL 11) + -s0 (C.wR 11) + (-s0 (C.wL 18) + s0 (C.wR 18)) + (C.wL 19 + -C.wR 19) +
            ((C.wL 10 + -C.wL 10) + (C.wR 10 + -C.wR 10)) := by rw [hcan, BitVec.add_zero]
        _ = C.wL 19 + -C.wR 19 + (s0 (C.wL 11) + -s0 (C.wR 11)) + (C.wL 10 + -C.wR 10) +
            (-s0 (C.wL 18) + s0 (C.wR 18) + (-C.wL 10 + C.wR 10)) := by ac_rfl
    rw [hcomb, C.h26, h33']; simp
  exact ⟨hz1, hz2, hz3, hq⟩

/-- Exact FIPS-180-4 40-round message schedule expansion predicate:
    `IsSha256Expand40 f` means `f t = sha256_s1 (f (t-2)) + f (t-7) + sha256_s0 (f (t-15)) + f (t-16)`
    for every `16 ≤ t < 40`. -/
def IsSha256Expand40 (f : Nat → BitVec 32) : Prop :=
  ∀ t, 16 ≤ t → t < 40 → f t = wStep sha256_s0 sha256_s1 (f (t - 16)) (f (t - 15)) (f (t - 7)) (f (t - 2))

/-- Bundled common words produced by the bijective `r40-003` 96-bit gauge lift (structured
    so each word stays compact in kernel terms without unfolding chains). -/
structure R40CommonLift where
  w0  : BitVec 32
  w1  : BitVec 32
  w2  : BitVec 32
  w3  : BitVec 32
  w4  : BitVec 32
  w5  : BitVec 32
  w6  : BitVec 32
  w7  : BitVec 32
  w8  : BitVec 32
  w20 : BitVec 32
  w21 : BitVec 32
  w22 : BitVec 32
  w23 : BitVec 32
  w24 : BitVec 32
  w26 : BitVec 32
  w27 : BitVec 32
  w29 : BitVec 32
  w30 : BitVec 32
  w31 : BitVec 32
  w32 : BitVec 32
  w33 : BitVec 32
  w34 : BitVec 32
  w35 : BitVec 32
  w36 : BitVec 32
  w37 : BitVec 32
  w38 : BitVec 32
  w39 : BitVec 32

/-- Construct the 27 lifted common words from an `r40-003` core `C` and arbitrary 96-bit gauge `(g20, g22, g24)`. -/
def buildR40Common (C : R40_003_Core 32 sha256_s0 sha256_s1)
    (g20 g22 g24 : BitVec 32) : R40CommonLift :=
  let w23 := sha256_s1_inv (C.wL 25 - C.wL 9 - sha256_s0 (C.wL 10) - C.wL 18)
  let w26 := wStep sha256_s0 sha256_s1 (C.wL 10) (C.wL 11) (C.wL 19) g24
  let w21 := C.wL 28 - sha256_s1 w26 - sha256_s0 (C.wL 13) - C.wL 12
  let w27 := wStep sha256_s0 sha256_s1 (C.wL 11) (C.wL 12) g20 (C.wL 25)
  let w29 := wStep sha256_s0 sha256_s1 (C.wL 13) (C.wL 14) g22 w27
  let w30 := wStep sha256_s0 sha256_s1 (C.wL 14) (C.wL 15) w23 (C.wL 28)
  let w8  := wBack sha256_s0 sha256_s1 g24 (C.wL 9) (C.wL 17) g22
  let w7  := wBack sha256_s0 sha256_s1 w23 w8 (C.wL 16) w21
  let w6  := wBack sha256_s0 sha256_s1 g22 w7 (C.wL 15) g20
  let w5  := wBack sha256_s0 sha256_s1 w21 w6 (C.wL 14) (C.wL 19)
  let w4  := wBack sha256_s0 sha256_s1 g20 w5 (C.wL 13) (C.wL 18)
  let w3  := wBack sha256_s0 sha256_s1 (C.wL 19) w4 (C.wL 12) (C.wL 17)
  let w2  := wBack sha256_s0 sha256_s1 (C.wL 18) w3 (C.wL 11) (C.wL 16)
  let w1  := wBack sha256_s0 sha256_s1 (C.wL 17) w2 (C.wL 10) (C.wL 15)
  let w0  := wBack sha256_s0 sha256_s1 (C.wL 16) w1 (C.wL 9) (C.wL 14)
  let w31 := wStep sha256_s0 sha256_s1 (C.wL 15) (C.wL 16) g24 w29
  let w32 := wStep sha256_s0 sha256_s1 (C.wL 16) (C.wL 17) (C.wL 25) w30
  let w33 := wStep sha256_s0 sha256_s1 (C.wL 17) (C.wL 18) w26 w31
  let w34 := wStep sha256_s0 sha256_s1 (C.wL 18) (C.wL 19) w27 w32
  let w35 := wStep sha256_s0 sha256_s1 (C.wL 19) g20 (C.wL 28) w33
  let w36 := wStep sha256_s0 sha256_s1 g20 w21 w29 w34
  let w37 := wStep sha256_s0 sha256_s1 w21 g22 w30 w35
  let w38 := wStep sha256_s0 sha256_s1 g22 w23 w31 w36
  let w39 := wStep sha256_s0 sha256_s1 w23 g24 w32 w37
  { w0, w1, w2, w3, w4, w5, w6, w7, w8,
    w20 := g20, w21, w22 := g22, w23, w24 := g24,
    w26, w27, w29, w30, w31, w32, w33, w34, w35, w36, w37, w38, w39 }

/-- Index into the lifted 40-word schedule for either lane (`core = C.wL` or `C.wR`). -/
def liftScheduleAt (S : R40CommonLift) (core : Nat → BitVec 32) : Nat → BitVec 32
  | 0 => S.w0 | 1 => S.w1 | 2 => S.w2 | 3 => S.w3 | 4 => S.w4
  | 5 => S.w5 | 6 => S.w6 | 7 => S.w7 | 8 => S.w8
  | 9 => core 9 | 10 => core 10 | 11 => core 11 | 12 => core 12
  | 13 => core 13 | 14 => core 14 | 15 => core 15 | 16 => core 16
  | 17 => core 17 | 18 => core 18 | 19 => core 19
  | 20 => S.w20 | 21 => S.w21 | 22 => S.w22 | 23 => S.w23 | 24 => S.w24
  | 25 => core 25 | 26 => S.w26 | 27 => S.w27 | 28 => core 28
  | 29 => S.w29 | 30 => S.w30 | 31 => S.w31 | 32 => S.w32 | 33 => S.w33
  | 34 => S.w34 | 35 => S.w35 | 36 => S.w36 | 37 => S.w37 | 38 => S.w38 | 39 => S.w39
  | _ => 0#32

/-- **Theorem 2c (Exact 40-Round `r40-003` Quotient & 96-Bit Gauge Bijection Theorem):**
    Given ANY `r40-003` 11-word core `C` satisfying the exact modular-difference equations
    (`C.h16..C.h35` plus `h30 : Δs1(W[28]) + ΔW[14] = 0`) and **ANY** 96-bit free gauge
    `(g20, g22, g24) : (BitVec 32)³`, let `S := buildR40Common C g20 g22 g24`,
    `fL := liftScheduleAt S C.wL`, `fR := liftScheduleAt S C.wR`. Then:
      1. BOTH lanes satisfy the FULL 40-round FIPS-180-4 SHA-256 message expansion,
      2. ALL 11 active words `W[9..14, 17..19, 25, 28]` equal `C.wL / C.wR` identically,
      3. ALL 29 inactive words match identically (`fL t = fR t`),
      4. The 96-bit gauge `(fL 20, fL 22, fL 24) = (g20, g22, g24)` is completely free! -/
theorem r40_003_quotient_gauge_lift_40r
    (C : R40_003_Core 32 sha256_s0 sha256_s1)
    (h30 : (sha256_s1 (C.wL 28) - sha256_s1 (C.wR 28)) + (C.wL 14 - C.wR 14) = 0#32)
    (g20 g22 g24 : BitVec 32) :
    let S := buildR40Common C g20 g22 g24
    let fL := liftScheduleAt S C.wL
    let fR := liftScheduleAt S C.wR
    IsSha256Expand40 fL ∧
    IsSha256Expand40 fR ∧
    (fL 20 = g20 ∧ fL 22 = g22 ∧ fL 24 = g24) ∧
    (∀ t, t < 40 →
      t ≠ 9 → t ≠ 10 → t ≠ 11 → t ≠ 12 → t ≠ 13 → t ≠ 14 →
      t ≠ 17 → t ≠ 18 → t ≠ 19 → t ≠ 25 → t ≠ 28 →
      fL t = fR t) := by
  intro S fL fR
  -- Abstract field equations of S so proofs never expand nested let-chains!
  have hS20 : S.w20 = g20 := rfl
  have hS22 : S.w22 = g22 := rfl
  have hS24 : S.w24 = g24 := rfl
  have hS23 : S.w23 = sha256_s1_inv (C.wL 25 - C.wL 9 - sha256_s0 (C.wL 10) - C.wL 18) := rfl
  have hS26 : S.w26 = wStep sha256_s0 sha256_s1 (C.wL 10) (C.wL 11) (C.wL 19) S.w24 := rfl
  have hS21 : S.w21 = C.wL 28 - sha256_s1 S.w26 - sha256_s0 (C.wL 13) - C.wL 12 := rfl
  have hS27 : S.w27 = wStep sha256_s0 sha256_s1 (C.wL 11) (C.wL 12) S.w20 (C.wL 25) := rfl
  have hS29 : S.w29 = wStep sha256_s0 sha256_s1 (C.wL 13) (C.wL 14) S.w22 S.w27 := rfl
  have hS30 : S.w30 = wStep sha256_s0 sha256_s1 (C.wL 14) (C.wL 15) S.w23 (C.wL 28) := rfl
  have hS8  : S.w8  = wBack sha256_s0 sha256_s1 S.w24 (C.wL 9) (C.wL 17) S.w22 := rfl
  have hS7  : S.w7  = wBack sha256_s0 sha256_s1 S.w23 S.w8 (C.wL 16) S.w21 := rfl
  have hS6  : S.w6  = wBack sha256_s0 sha256_s1 S.w22 S.w7 (C.wL 15) S.w20 := rfl
  have hS5  : S.w5  = wBack sha256_s0 sha256_s1 S.w21 S.w6 (C.wL 14) (C.wL 19) := rfl
  have hS4  : S.w4  = wBack sha256_s0 sha256_s1 S.w20 S.w5 (C.wL 13) (C.wL 18) := rfl
  have hS3  : S.w3  = wBack sha256_s0 sha256_s1 (C.wL 19) S.w4 (C.wL 12) (C.wL 17) := rfl
  have hS2  : S.w2  = wBack sha256_s0 sha256_s1 (C.wL 18) S.w3 (C.wL 11) (C.wL 16) := rfl
  have hS1  : S.w1  = wBack sha256_s0 sha256_s1 (C.wL 17) S.w2 (C.wL 10) (C.wL 15) := rfl
  have hS0  : S.w0  = wBack sha256_s0 sha256_s1 (C.wL 16) S.w1 (C.wL 9) (C.wL 14) := rfl
  have hS31 : S.w31 = wStep sha256_s0 sha256_s1 (C.wL 15) (C.wL 16) S.w24 S.w29 := rfl
  have hS32 : S.w32 = wStep sha256_s0 sha256_s1 (C.wL 16) (C.wL 17) (C.wL 25) S.w30 := rfl
  have hS33 : S.w33 = wStep sha256_s0 sha256_s1 (C.wL 17) (C.wL 18) S.w26 S.w31 := rfl
  have hS34 : S.w34 = wStep sha256_s0 sha256_s1 (C.wL 18) (C.wL 19) S.w27 S.w32 := rfl
  have hS35 : S.w35 = wStep sha256_s0 sha256_s1 (C.wL 19) S.w20 (C.wL 28) S.w33 := rfl
  have hS36 : S.w36 = wStep sha256_s0 sha256_s1 S.w20 S.w21 S.w29 S.w34 := rfl
  have hS37 : S.w37 = wStep sha256_s0 sha256_s1 S.w21 S.w22 S.w30 S.w35 := rfl
  have hS38 : S.w38 = wStep sha256_s0 sha256_s1 S.w22 S.w23 S.w31 S.w36 := rfl
  have hS39 : S.w39 = wStep sha256_s0 sha256_s1 S.w23 S.w24 S.w32 S.w37 := rfl
  -- Lane-difference sum equalities from C.h16..h35 + h30:
  have eq16_s : sha256_s1 (C.wL 14) + C.wL 9 = sha256_s1 (C.wR 14) + C.wR 9 := by
    have h := C.h16; rw [BitVec.add_comm] at h; exact eq_add_of_diff_sum_zero h
  have eq17_s : C.wL 17 - C.wL 10 = C.wR 17 - C.wR 10 :=
    eq_sub_of_diff_eq (bv_eq_of_sub_eq_zero C.h17)
  have eq18_s : C.wL 18 - C.wL 11 = C.wR 18 - C.wR 11 :=
    eq_sub_of_diff_eq (bv_eq_of_sub_eq_zero C.h18)
  have eq19_s : C.wL 19 - sha256_s1 (C.wL 17) - C.wL 12 =
      C.wR 19 - sha256_s1 (C.wR 17) - C.wR 12 := by
    apply bv_eq_of_sub_eq_zero
    have h := C.h19
    simp only [bv_sub_eq, bv_neg_add, BitVec.neg_neg] at h ⊢
    have h1 : C.wL 19 + -sha256_s1 (C.wL 17) + -C.wL 12 +
        (-C.wR 19 + sha256_s1 (C.wR 17) + C.wR 12) =
        C.wL 19 + -C.wR 19 + (-sha256_s1 (C.wL 17) + sha256_s1 (C.wR 17)) +
        (-C.wL 12 + C.wR 12) := by ac_rfl
    rw [h1, h]
  have eq20_s : sha256_s1 (C.wL 18) + C.wL 13 = sha256_s1 (C.wR 18) + C.wR 13 :=
    eq_add_of_diff_sum_zero C.h20
  have eq21_s : sha256_s1 (C.wL 19) + C.wL 14 = sha256_s1 (C.wR 19) + C.wR 14 :=
    eq_add_of_diff_sum_zero C.h21
  have eq24_s : C.wL 17 + sha256_s0 (C.wL 9) = C.wR 17 + sha256_s0 (C.wR 9) :=
    eq_add_of_diff_sum_zero C.h24
  have eq25_s : C.wL 25 - C.wL 9 - sha256_s0 (C.wL 10) - C.wL 18 =
      C.wR 25 - C.wR 9 - sha256_s0 (C.wR 10) - C.wR 18 := by
    apply bv_eq_of_sub_eq_zero
    have h := C.h25
    simp only [bv_sub_eq, bv_neg_add, BitVec.neg_neg] at h ⊢
    have h1 : C.wL 25 + -C.wL 9 + -sha256_s0 (C.wL 10) + -C.wL 18 +
        (-C.wR 25 + C.wR 9 + sha256_s0 (C.wR 10) + C.wR 18) =
        (C.wL 25 + -C.wR 25) +
        -((C.wL 18 + -C.wR 18) + (sha256_s0 (C.wL 10) + -sha256_s0 (C.wR 10)) + (C.wL 9 + -C.wR 9)) := by
      simp only [bv_neg_add, BitVec.neg_neg]; ac_rfl
    rw [h1, h, bv_add_neg_self]
  have eq26_s : C.wL 19 + sha256_s0 (C.wL 11) + C.wL 10 =
      C.wR 19 + sha256_s0 (C.wR 11) + C.wR 10 :=
    eq_add3_of_diff_sum_zero C.h26
  have eq27_s : sha256_s1 (C.wL 25) + sha256_s0 (C.wL 12) + C.wL 11 =
      sha256_s1 (C.wR 25) + sha256_s0 (C.wR 12) + C.wR 11 :=
    eq_add3_of_diff_sum_zero C.h27
  have eq28_s : C.wL 28 - sha256_s0 (C.wL 13) - C.wL 12 =
      C.wR 28 - sha256_s0 (C.wR 13) - C.wR 12 := by
    apply bv_eq_of_sub_eq_zero
    have h := C.h28
    simp only [bv_sub_eq, bv_neg_add, BitVec.neg_neg] at h ⊢
    have h1 : C.wL 28 + -sha256_s0 (C.wL 13) + -C.wL 12 +
        (-C.wR 28 + sha256_s0 (C.wR 13) + C.wR 12) =
        (C.wL 28 + -C.wR 28) +
        -((sha256_s0 (C.wL 13) + -sha256_s0 (C.wR 13)) + (C.wL 12 + -C.wR 12)) := by
      simp only [bv_neg_add, BitVec.neg_neg]; ac_rfl
    rw [h1, h, bv_add_neg_self]
  have eq29_s : sha256_s0 (C.wL 14) + C.wL 13 = sha256_s0 (C.wR 14) + C.wR 13 :=
    eq_add_of_diff_sum_zero C.h29
  have eq30_s : sha256_s1 (C.wL 28) + C.wL 14 = sha256_s1 (C.wR 28) + C.wR 14 :=
    eq_add_of_diff_sum_zero h30
  have eq32_s : C.wL 25 + sha256_s0 (C.wL 17) = C.wR 25 + sha256_s0 (C.wR 17) :=
    eq_add_of_diff_sum_zero C.h32
  have eq33_s : sha256_s0 (C.wL 18) + C.wL 17 = sha256_s0 (C.wR 18) + C.wR 17 :=
    eq_add_of_diff_sum_zero C.h33
  have eq34_s : sha256_s0 (C.wL 19) + C.wL 18 = sha256_s0 (C.wR 19) + C.wR 18 :=
    eq_add_of_diff_sum_zero C.h34
  have eq35_s : C.wL 28 + C.wL 19 = C.wR 28 + C.wR 19 :=
    eq_add_of_diff_sum_zero C.h35
  refine ⟨?_, ?_, ⟨hS20, hS22, hS24⟩, ?_⟩
  · -- Lane L: full 40-round expansion for t = 16..39
    intro t ht1 ht2
    match t with
    | 16 => change C.wL 16 = wStep sha256_s0 sha256_s1 S.w0 S.w1 (C.wL 9) (C.wL 14); rw [hS0, wStep_wBack_right]
    | 17 => change C.wL 17 = wStep sha256_s0 sha256_s1 S.w1 S.w2 (C.wL 10) (C.wL 15); rw [hS1, wStep_wBack_right]
    | 18 => change C.wL 18 = wStep sha256_s0 sha256_s1 S.w2 S.w3 (C.wL 11) (C.wL 16); rw [hS2, wStep_wBack_right]
    | 19 => change C.wL 19 = wStep sha256_s0 sha256_s1 S.w3 S.w4 (C.wL 12) (C.wL 17); rw [hS3, wStep_wBack_right]
    | 20 => change S.w20 = wStep sha256_s0 sha256_s1 S.w4 S.w5 (C.wL 13) (C.wL 18); rw [hS4, wStep_wBack_right]
    | 21 => change S.w21 = wStep sha256_s0 sha256_s1 S.w5 S.w6 (C.wL 14) (C.wL 19); rw [hS5, wStep_wBack_right]
    | 22 => change S.w22 = wStep sha256_s0 sha256_s1 S.w6 S.w7 (C.wL 15) S.w20; rw [hS6, wStep_wBack_right]
    | 23 => change S.w23 = wStep sha256_s0 sha256_s1 S.w7 S.w8 (C.wL 16) S.w21; rw [hS7, wStep_wBack_right]
    | 24 => change S.w24 = wStep sha256_s0 sha256_s1 S.w8 (C.wL 9) (C.wL 17) S.w22; rw [hS8, wStep_wBack_right]
    | 25 =>
      change C.wL 25 = wStep sha256_s0 sha256_s1 (C.wL 9) (C.wL 10) (C.wL 18) S.w23
      dsimp only [wStep]
      rw [hS23, sha256_s1_inv_right]
      simp only [bv_sub_eq]
      have h1 : C.wL 25 + -C.wL 9 + -sha256_s0 (C.wL 10) + -C.wL 18 +
          C.wL 18 + sha256_s0 (C.wL 10) + C.wL 9 =
          C.wL 25 + (C.wL 9 + -C.wL 9) + (sha256_s0 (C.wL 10) + -sha256_s0 (C.wL 10)) +
          (C.wL 18 + -C.wL 18) := by ac_rfl
      rw [h1, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
          BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]
    | 26 => exact hS26
    | 27 => exact hS27
    | 28 =>
      change C.wL 28 = wStep sha256_s0 sha256_s1 (C.wL 12) (C.wL 13) S.w21 S.w26
      dsimp only [wStep]
      rw [hS21]
      simp only [bv_sub_eq]
      have h1 : sha256_s1 S.w26 + (C.wL 28 + -sha256_s1 S.w26 + -sha256_s0 (C.wL 13) + -C.wL 12) +
          sha256_s0 (C.wL 13) + C.wL 12 =
          C.wL 28 + (sha256_s1 S.w26 + -sha256_s1 S.w26) +
          (sha256_s0 (C.wL 13) + -sha256_s0 (C.wL 13)) + (C.wL 12 + -C.wL 12) := by ac_rfl
      rw [h1, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
          BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]
    | 29 => exact hS29
    | 30 => exact hS30
    | 31 => exact hS31
    | 32 => exact hS32
    | 33 => exact hS33
    | 34 => exact hS34
    | 35 => exact hS35
    | 36 => exact hS36
    | 37 => exact hS37
    | 38 => exact hS38
    | 39 => exact hS39
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 => omega
    | n + 40 => omega
  · -- Lane R: full 40-round expansion for t = 16..39
    intro t ht1 ht2
    match t with
    | 16 =>
      change C.wR 16 = wStep sha256_s0 sha256_s1 S.w0 S.w1 (C.wR 9) (C.wR 14)
      dsimp only [wStep]
      rw [← C.eq16, ← eq16_s, hS0]
      exact (wStep_wBack_right sha256_s0 sha256_s1 (C.wL 16) S.w1 (C.wL 9) (C.wL 14)).symm
    | 17 =>
      change C.wR 17 = wStep sha256_s0 sha256_s1 S.w1 S.w2 (C.wR 10) (C.wR 15)
      dsimp only [wStep]
      rw [← C.eq15, hS1]; dsimp only [wBack]
      have h2 : C.wR 17 = (C.wL 17 - C.wL 10) + C.wR 10 := by rw [eq17_s, bv_sub_add_cancel]
      rw [h2]; simp only [bv_sub_eq]
      have h3 : sha256_s1 (C.wL 15) + C.wR 10 + sha256_s0 S.w2 +
          (C.wL 17 + -sha256_s1 (C.wL 15) + -C.wL 10 + -sha256_s0 S.w2) =
          C.wL 17 + -C.wL 10 + C.wR 10 +
          (sha256_s1 (C.wL 15) + -sha256_s1 (C.wL 15)) +
          (sha256_s0 S.w2 + -sha256_s0 S.w2) := by ac_rfl
      rw [h3, bv_add_neg_self, bv_add_neg_self, BitVec.add_zero, BitVec.add_zero]
    | 18 =>
      change C.wR 18 = wStep sha256_s0 sha256_s1 S.w2 S.w3 (C.wR 11) (C.wR 16)
      dsimp only [wStep]
      rw [← C.eq16, hS2]; dsimp only [wBack]
      have h2 : C.wR 18 = (C.wL 18 - C.wL 11) + C.wR 11 := by rw [eq18_s, bv_sub_add_cancel]
      rw [h2]; simp only [bv_sub_eq]
      have h3 : sha256_s1 (C.wL 16) + C.wR 11 + sha256_s0 S.w3 +
          (C.wL 18 + -sha256_s1 (C.wL 16) + -C.wL 11 + -sha256_s0 S.w3) =
          C.wL 18 + -C.wL 11 + C.wR 11 +
          (sha256_s1 (C.wL 16) + -sha256_s1 (C.wL 16)) +
          (sha256_s0 S.w3 + -sha256_s0 S.w3) := by ac_rfl
      rw [h3, bv_add_neg_self, bv_add_neg_self, BitVec.add_zero, BitVec.add_zero]
    | 19 =>
      change C.wR 19 = wStep sha256_s0 sha256_s1 S.w3 S.w4 (C.wR 12) (C.wR 17)
      dsimp only [wStep]
      rw [hS3]; dsimp only [wBack]
      have h2 : C.wR 19 = (C.wL 19 - sha256_s1 (C.wL 17) - C.wL 12) +
          sha256_s1 (C.wR 17) + C.wR 12 := by
        rw [eq19_s]; simp only [bv_sub_eq]
        have hx : C.wR 19 + -sha256_s1 (C.wR 17) + -C.wR 12 + sha256_s1 (C.wR 17) + C.wR 12 =
            C.wR 19 + (sha256_s1 (C.wR 17) + -sha256_s1 (C.wR 17)) + (C.wR 12 + -C.wR 12) := by ac_rfl
        rw [hx, bv_add_neg_self, bv_add_neg_self, BitVec.add_zero, BitVec.add_zero]
      rw [h2]; simp only [bv_sub_eq]
      have h3 : sha256_s1 (C.wR 17) + C.wR 12 + sha256_s0 S.w4 +
          (C.wL 19 + -sha256_s1 (C.wL 17) + -C.wL 12 + -sha256_s0 S.w4) =
          C.wL 19 + -sha256_s1 (C.wL 17) + -C.wL 12 + sha256_s1 (C.wR 17) + C.wR 12 +
          (sha256_s0 S.w4 + -sha256_s0 S.w4) := by ac_rfl
      rw [h3, bv_add_neg_self, BitVec.add_zero]
    | 20 =>
      change S.w20 = wStep sha256_s0 sha256_s1 S.w4 S.w5 (C.wR 13) (C.wR 18)
      dsimp only [wStep]
      rw [← eq20_s, hS4]
      exact (wStep_wBack_right sha256_s0 sha256_s1 S.w20 S.w5 (C.wL 13) (C.wL 18)).symm
    | 21 =>
      change S.w21 = wStep sha256_s0 sha256_s1 S.w5 S.w6 (C.wR 14) (C.wR 19)
      dsimp only [wStep]
      rw [← eq21_s, hS5]
      exact (wStep_wBack_right sha256_s0 sha256_s1 S.w21 S.w6 (C.wL 14) (C.wL 19)).symm
    | 22 =>
      change S.w22 = wStep sha256_s0 sha256_s1 S.w6 S.w7 (C.wR 15) S.w20
      rw [← C.eq15, hS6, wStep_wBack_right]
    | 23 =>
      change S.w23 = wStep sha256_s0 sha256_s1 S.w7 S.w8 (C.wR 16) S.w21
      rw [← C.eq16, hS7, wStep_wBack_right]
    | 24 =>
      change S.w24 = wStep sha256_s0 sha256_s1 S.w8 (C.wR 9) (C.wR 17) S.w22
      dsimp only [wStep]
      have hre : sha256_s1 S.w22 + C.wR 17 + sha256_s0 (C.wR 9) + S.w8 =
          sha256_s1 S.w22 + (C.wR 17 + sha256_s0 (C.wR 9)) + S.w8 := by ac_rfl
      have hre2 : sha256_s1 S.w22 + (C.wL 17 + sha256_s0 (C.wL 9)) + S.w8 =
          wStep sha256_s0 sha256_s1 S.w8 (C.wL 9) (C.wL 17) S.w22 := by dsimp only [wStep]; ac_rfl
      rw [hre, ← eq24_s, hre2, hS8, wStep_wBack_right]
    | 25 =>
      change C.wR 25 = wStep sha256_s0 sha256_s1 (C.wR 9) (C.wR 10) (C.wR 18) S.w23
      dsimp only [wStep]
      rw [hS23, sha256_s1_inv_right, eq25_s]
      simp only [bv_sub_eq]
      have h1 : C.wR 25 + -C.wR 9 + -sha256_s0 (C.wR 10) + -C.wR 18 +
          C.wR 18 + sha256_s0 (C.wR 10) + C.wR 9 =
          C.wR 25 + (C.wR 9 + -C.wR 9) + (sha256_s0 (C.wR 10) + -sha256_s0 (C.wR 10)) +
          (C.wR 18 + -C.wR 18) := by ac_rfl
      rw [h1, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
          BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]
    | 26 =>
      change S.w26 = wStep sha256_s0 sha256_s1 (C.wR 10) (C.wR 11) (C.wR 19) S.w24
      rw [hS26]; dsimp only [wStep]
      have h1 : sha256_s1 S.w24 + C.wL 19 + sha256_s0 (C.wL 11) + C.wL 10 =
          sha256_s1 S.w24 + (C.wL 19 + sha256_s0 (C.wL 11) + C.wL 10) := by ac_rfl
      have h2 : sha256_s1 S.w24 + C.wR 19 + sha256_s0 (C.wR 11) + C.wR 10 =
          sha256_s1 S.w24 + (C.wR 19 + sha256_s0 (C.wR 11) + C.wR 10) := by ac_rfl
      rw [h1, h2, eq26_s]
    | 27 =>
      change S.w27 = wStep sha256_s0 sha256_s1 (C.wR 11) (C.wR 12) S.w20 (C.wR 25)
      rw [hS27]; dsimp only [wStep]
      have h1 : sha256_s1 (C.wL 25) + S.w20 + sha256_s0 (C.wL 12) + C.wL 11 =
          S.w20 + (sha256_s1 (C.wL 25) + sha256_s0 (C.wL 12) + C.wL 11) := by ac_rfl
      have h2 : sha256_s1 (C.wR 25) + S.w20 + sha256_s0 (C.wR 12) + C.wR 11 =
          S.w20 + (sha256_s1 (C.wR 25) + sha256_s0 (C.wR 12) + C.wR 11) := by ac_rfl
      rw [h1, h2, eq27_s]
    | 28 =>
      change C.wR 28 = wStep sha256_s0 sha256_s1 (C.wR 12) (C.wR 13) S.w21 S.w26
      dsimp only [wStep]
      rw [hS21]
      have hrew : C.wL 28 - sha256_s1 S.w26 - sha256_s0 (C.wL 13) - C.wL 12 =
          (C.wL 28 - sha256_s0 (C.wL 13) - C.wL 12) - sha256_s1 S.w26 := by
        simp only [bv_sub_eq]; ac_rfl
      rw [hrew, eq28_s]
      simp only [bv_sub_eq]
      have h1 : sha256_s1 S.w26 +
          (C.wR 28 + -sha256_s0 (C.wR 13) + -C.wR 12 + -sha256_s1 S.w26) +
          sha256_s0 (C.wR 13) + C.wR 12 =
          C.wR 28 + (sha256_s1 S.w26 + -sha256_s1 S.w26) +
          (sha256_s0 (C.wR 13) + -sha256_s0 (C.wR 13)) + (C.wR 12 + -C.wR 12) := by ac_rfl
      rw [h1, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
          BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]
    | 29 =>
      change S.w29 = wStep sha256_s0 sha256_s1 (C.wR 13) (C.wR 14) S.w22 S.w27
      rw [hS29]; dsimp only [wStep]
      have h1 : sha256_s1 S.w27 + S.w22 + sha256_s0 (C.wL 14) + C.wL 13 =
          sha256_s1 S.w27 + S.w22 + (sha256_s0 (C.wL 14) + C.wL 13) := by ac_rfl
      have h2 : sha256_s1 S.w27 + S.w22 + sha256_s0 (C.wR 14) + C.wR 13 =
          sha256_s1 S.w27 + S.w22 + (sha256_s0 (C.wR 14) + C.wR 13) := by ac_rfl
      rw [h1, h2, eq29_s]
    | 30 =>
      change S.w30 = wStep sha256_s0 sha256_s1 (C.wR 14) (C.wR 15) S.w23 (C.wR 28)
      rw [hS30, ← C.eq15]; dsimp only [wStep]
      have h1 : sha256_s1 (C.wL 28) + S.w23 + sha256_s0 (C.wL 15) + C.wL 14 =
          S.w23 + sha256_s0 (C.wL 15) + (sha256_s1 (C.wL 28) + C.wL 14) := by ac_rfl
      have h2 : sha256_s1 (C.wR 28) + S.w23 + sha256_s0 (C.wL 15) + C.wR 14 =
          S.w23 + sha256_s0 (C.wL 15) + (sha256_s1 (C.wR 28) + C.wR 14) := by ac_rfl
      rw [h1, h2, eq30_s]
    | 31 =>
      change S.w31 = wStep sha256_s0 sha256_s1 (C.wR 15) (C.wR 16) S.w24 S.w29
      rw [hS31, ← C.eq15, ← C.eq16]
    | 32 =>
      change S.w32 = wStep sha256_s0 sha256_s1 (C.wR 16) (C.wR 17) (C.wR 25) S.w30
      rw [hS32, ← C.eq16]; dsimp only [wStep]
      have h1 : sha256_s1 S.w30 + C.wL 25 + sha256_s0 (C.wL 17) + C.wL 16 =
          sha256_s1 S.w30 + C.wL 16 + (C.wL 25 + sha256_s0 (C.wL 17)) := by ac_rfl
      have h2 : sha256_s1 S.w30 + C.wR 25 + sha256_s0 (C.wR 17) + C.wL 16 =
          sha256_s1 S.w30 + C.wL 16 + (C.wR 25 + sha256_s0 (C.wR 17)) := by ac_rfl
      rw [h1, h2, eq32_s]
    | 33 =>
      change S.w33 = wStep sha256_s0 sha256_s1 (C.wR 17) (C.wR 18) S.w26 S.w31
      rw [hS33]; dsimp only [wStep]
      have h1 : sha256_s1 S.w31 + S.w26 + sha256_s0 (C.wL 18) + C.wL 17 =
          sha256_s1 S.w31 + S.w26 + (sha256_s0 (C.wL 18) + C.wL 17) := by ac_rfl
      have h2 : sha256_s1 S.w31 + S.w26 + sha256_s0 (C.wR 18) + C.wR 17 =
          sha256_s1 S.w31 + S.w26 + (sha256_s0 (C.wR 18) + C.wR 17) := by ac_rfl
      rw [h1, h2, eq33_s]
    | 34 =>
      change S.w34 = wStep sha256_s0 sha256_s1 (C.wR 18) (C.wR 19) S.w27 S.w32
      rw [hS34]; dsimp only [wStep]
      have h1 : sha256_s1 S.w32 + S.w27 + sha256_s0 (C.wL 19) + C.wL 18 =
          sha256_s1 S.w32 + S.w27 + (sha256_s0 (C.wL 19) + C.wL 18) := by ac_rfl
      have h2 : sha256_s1 S.w32 + S.w27 + sha256_s0 (C.wR 19) + C.wR 18 =
          sha256_s1 S.w32 + S.w27 + (sha256_s0 (C.wR 19) + C.wR 18) := by ac_rfl
      rw [h1, h2, eq34_s]
    | 35 =>
      change S.w35 = wStep sha256_s0 sha256_s1 (C.wR 19) S.w20 (C.wR 28) S.w33
      rw [hS35]; dsimp only [wStep]
      have h1 : sha256_s1 S.w33 + C.wL 28 + sha256_s0 S.w20 + C.wL 19 =
          sha256_s1 S.w33 + sha256_s0 S.w20 + (C.wL 28 + C.wL 19) := by ac_rfl
      have h2 : sha256_s1 S.w33 + C.wR 28 + sha256_s0 S.w20 + C.wR 19 =
          sha256_s1 S.w33 + sha256_s0 S.w20 + (C.wR 28 + C.wR 19) := by ac_rfl
      rw [h1, h2, eq35_s]
    | 36 => exact hS36
    | 37 => exact hS37
    | 38 => exact hS38
    | 39 => exact hS39
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 => omega
    | n + 40 => omega
  · -- All 29 inactive indices match identically across both lanes!
    intro t ht h9 h10 h11 h12 h13 h14 h17 h18 h19 h25 h28
    match t with
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 => rfl
    | 15 => exact C.eq15
    | 16 => exact C.eq16
    | 20 | 21 | 22 | 23 | 24 | 26 | 27 | 29 | 30 | 31 | 32 | 33 | 34 | 35 | 36 | 37 | 38 | 39 => rfl
    | 9  => exact False.elim (h9 rfl)
    | 10 => exact False.elim (h10 rfl)
    | 11 => exact False.elim (h11 rfl)
    | 12 => exact False.elim (h12 rfl)
    | 13 => exact False.elim (h13 rfl)
    | 14 => exact False.elim (h14 rfl)
    | 17 => exact False.elim (h17 rfl)
    | 18 => exact False.elim (h18 rfl)
    | 19 => exact False.elim (h19 rfl)
    | 25 => exact False.elim (h25 rfl)
    | 28 => exact False.elim (h28 rfl)
    | n + 40 => omega

-- ============================================================================
-- Section 3: Exact 2-Step Coupled Eliminators (`--dual-e2` & `--elim-e2`)
--            and `S037a` Zero-A-Spine Collapse Laws (All Widths `w`)
-- ============================================================================

/-- Generic `w`-bit SHA-2 compression trace indexed by integer step `t : Int`
    (with initial chaining state at `t ∈ {-4, -3, -2, -1}` and round `t ≥ 0` writing `A t, E t`). -/
structure Sha2Trace (w : Nat) (S0 S1 : BitVec w → BitVec w)
    (Ch Maj : BitVec w → BitVec w → BitVec w → BitVec w) where
  A : Int → BitVec w
  E : Int → BitVec w
  W : Int → BitVec w
  K : Int → BitVec w
  hA : ∀ t, 0 ≤ t →
    A t = E (t - 4) + S1 (E (t - 1)) + Ch (E (t - 1)) (E (t - 2)) (E (t - 3)) + K t + W t +
          (S0 (A (t - 1)) + Maj (A (t - 1)) (A (t - 2)) (A (t - 3)))
  hE : ∀ t, 0 ≤ t →
    E t = A (t - 4) +
          (E (t - 4) + S1 (E (t - 1)) + Ch (E (t - 1)) (E (t - 2)) (E (t - 3)) + K t + W t)

/-- `T1`-eliminated AE identity on any single SHA-2 trace (`t ≥ 0`):
    `E t = A t + A (t - 4) - (S0 (A (t - 1)) + Maj (A (t - 1)) (A (t - 2)) (A (t - 3)))`. -/
theorem trace_ae_elim {w : Nat} {S0 S1 : BitVec w → BitVec w}
    {Ch Maj : BitVec w → BitVec w → BitVec w → BitVec w}
    (T : Sha2Trace w S0 S1 Ch Maj) (t : Int) (ht : 0 ≤ t) :
    T.E t = T.A t + T.A (t - 4) - (S0 (T.A (t - 1)) + Maj (T.A (t - 1)) (T.A (t - 2)) (T.A (t - 3))) := by
  rw [T.hA t ht, T.hE t ht]
  let t1 := T.E (t - 4) + S1 (T.E (t - 1)) + Ch (T.E (t - 1)) (T.E (t - 2)) (T.E (t - 3)) + T.K t + T.W t
  let t2 := S0 (T.A (t - 1)) + Maj (T.A (t - 1)) (T.A (t - 2)) (T.A (t - 3))
  change T.A (t - 4) + t1 = (t1 + t2) + T.A (t - 4) - t2
  simp only [bv_sub_eq]
  have h1 : t1 + t2 + T.A (t - 4) + -t2 = T.A (t - 4) + t1 + (t2 + -t2) := by ac_rfl
  rw [h1, bv_add_neg_self, BitVec.add_zero]

/-- **Theorem 3a (All-Width `--elim-e2` `'2'` Coupled 2-Step Difference Law):**
    Substituting `E i = A i + A (i-4) - T2 i` into `E (i+4)` eliminates `E i` completely,
    certifying `shaman --elim-e2` and Quotient-4BP `c q_delta 2` for ALL widths `w`. -/
theorem sha2_elim_e2_identity {w : Nat} {S0 S1 : BitVec w → BitVec w}
    {Ch Maj : BitVec w → BitVec w → BitVec w → BitVec w}
    (L R : Sha2Trace w S0 S1 Ch Maj) (hK : ∀ t, L.K t = R.K t)
    (i : Int) (hi : 0 ≤ i) :
    let ip := i + 4
    let dT2_i := (S0 (L.A (i - 1)) - S0 (R.A (i - 1))) +
                 (Maj (L.A (i - 1)) (L.A (i - 2)) (L.A (i - 3)) -
                  Maj (R.A (i - 1)) (R.A (i - 2)) (R.A (i - 3)))
    (L.E ip - R.E ip) - ((L.A i - R.A i) + (L.A i - R.A i)) - (L.A (i - 4) - R.A (i - 4)) +
      dT2_i - (S1 (L.E (ip - 1)) - S1 (R.E (ip - 1))) -
      (Ch (L.E (ip - 1)) (L.E (ip - 2)) (L.E (ip - 3)) -
       Ch (R.E (ip - 1)) (R.E (ip - 2)) (R.E (ip - 3))) -
      (L.W ip - R.W ip) = 0#w := by
  have hip : 0 ≤ i + 4 := by omega
  have hsub : i + 4 - 4 = i := by omega
  have hEL := L.hE (i + 4) hip
  have hER := R.hE (i + 4) hip
  rw [hsub] at hEL hER
  have hEiL := trace_ae_elim L i hi
  have hEiR := trace_ae_elim R i hi
  dsimp only
  rw [hEL, hER, hEiL, hEiR, hK (i + 4)]
  simp only [bv_sub_eq, bv_neg_add, BitVec.neg_neg]
  have hzero : ∀ x : BitVec w, x + -x = 0#w := bv_add_neg_self
  have hre :
      L.A i + (L.A i + L.A (i - 4) + (-S0 (L.A (i - 1)) + -Maj (L.A (i - 1)) (L.A (i - 2)) (L.A (i - 3))) +
        S1 (L.E (i + 4 - 1)) + Ch (L.E (i + 4 - 1)) (L.E (i + 4 - 2)) (L.E (i + 4 - 3)) + R.K (i + 4) + L.W (i + 4)) +
      (-R.A i + (-R.A i + -R.A (i - 4) + (S0 (R.A (i - 1)) + Maj (R.A (i - 1)) (R.A (i - 2)) (R.A (i - 3))) +
        -S1 (R.E (i + 4 - 1)) + -Ch (R.E (i + 4 - 1)) (R.E (i + 4 - 2)) (R.E (i + 4 - 3)) + -R.K (i + 4) + -R.W (i + 4))) +
      (-L.A i + R.A i + (-L.A i + R.A i)) + (-L.A (i - 4) + R.A (i - 4)) +
      (S0 (L.A (i - 1)) + -S0 (R.A (i - 1)) +
        (Maj (L.A (i - 1)) (L.A (i - 2)) (L.A (i - 3)) + -Maj (R.A (i - 1)) (R.A (i - 2)) (R.A (i - 3)))) +
      (-S1 (L.E (i + 4 - 1)) + S1 (R.E (i + 4 - 1))) +
      (-Ch (L.E (i + 4 - 1)) (L.E (i + 4 - 2)) (L.E (i + 4 - 3)) +
        Ch (R.E (i + 4 - 1)) (R.E (i + 4 - 2)) (R.E (i + 4 - 3))) +
      (-L.W (i + 4) + R.W (i + 4)) =
      (L.A i + -L.A i) + (L.A i + -L.A i) + (R.A i + -R.A i) + (R.A i + -R.A i) +
      (L.A (i - 4) + -L.A (i - 4)) + (R.A (i - 4) + -R.A (i - 4)) +
      (S0 (L.A (i - 1)) + -S0 (L.A (i - 1))) + (S0 (R.A (i - 1)) + -S0 (R.A (i - 1))) +
      (Maj (L.A (i - 1)) (L.A (i - 2)) (L.A (i - 3)) + -Maj (L.A (i - 1)) (L.A (i - 2)) (L.A (i - 3))) +
      (Maj (R.A (i - 1)) (R.A (i - 2)) (R.A (i - 3)) + -Maj (R.A (i - 1)) (R.A (i - 2)) (R.A (i - 3))) +
      (S1 (L.E (i + 4 - 1)) + -S1 (L.E (i + 4 - 1))) + (S1 (R.E (i + 4 - 1)) + -S1 (R.E (i + 4 - 1))) +
      (Ch (L.E (i + 4 - 1)) (L.E (i + 4 - 2)) (L.E (i + 4 - 3)) + -Ch (L.E (i + 4 - 1)) (L.E (i + 4 - 2)) (L.E (i + 4 - 3))) +
      (Ch (R.E (i + 4 - 1)) (R.E (i + 4 - 2)) (R.E (i + 4 - 3)) + -Ch (R.E (i + 4 - 1)) (R.E (i + 4 - 2)) (R.E (i + 4 - 3))) +
      (R.K (i + 4) + -R.K (i + 4)) + (L.W (i + 4) + -L.W (i + 4)) + (R.W (i + 4) + -R.W (i + 4)) := by
    ac_rfl
  rw [hre]; simp only [hzero, BitVec.add_zero]

/-- **Theorem 3b (All-Width `--dual-e2` `'D'` Coupled 2-Step Difference Law):**
    Eliminating BOTH `E[i]` and `E[i+4]` directly yields the 10-term `A`-coupled equation
    certifying `shaman --dual-e2` and Quotient-4BP `c q_delta D` for ALL widths `w`. -/
theorem sha2_dual_e2_identity {w : Nat} {S0 S1 : BitVec w → BitVec w}
    {Ch Maj : BitVec w → BitVec w → BitVec w → BitVec w}
    (L R : Sha2Trace w S0 S1 Ch Maj) (hK : ∀ t, L.K t = R.K t)
    (i : Int) (hi : 0 ≤ i) :
    let ip := i + 4
    let dT2_i := (S0 (L.A (i - 1)) - S0 (R.A (i - 1))) +
                 (Maj (L.A (i - 1)) (L.A (i - 2)) (L.A (i - 3)) -
                  Maj (R.A (i - 1)) (R.A (i - 2)) (R.A (i - 3)))
    let dT2_ip := (S0 (L.A (ip - 1)) - S0 (R.A (ip - 1))) +
                  (Maj (L.A (ip - 1)) (L.A (ip - 2)) (L.A (ip - 3)) -
                   Maj (R.A (ip - 1)) (R.A (ip - 2)) (R.A (ip - 3)))
    (L.A ip - R.A ip) - (L.A i - R.A i) - (L.A (i - 4) - R.A (i - 4)) -
      dT2_ip + dT2_i - (S1 (L.E (ip - 1)) - S1 (R.E (ip - 1))) -
      (Ch (L.E (ip - 1)) (L.E (ip - 2)) (L.E (ip - 3)) -
       Ch (R.E (ip - 1)) (R.E (ip - 2)) (R.E (ip - 3))) -
      (L.W ip - R.W ip) = 0#w := by
  have hip : 0 ≤ i + 4 := by omega
  have hsub : i + 4 - 4 = i := by omega
  have hAL := L.hA (i + 4) hip
  have hAR := R.hA (i + 4) hip
  rw [hsub] at hAL hAR
  have hEiL := trace_ae_elim L i hi
  have hEiR := trace_ae_elim R i hi
  dsimp only
  rw [hAL, hAR, hEiL, hEiR, hK (i + 4)]
  simp only [bv_sub_eq, bv_neg_add, BitVec.neg_neg]
  have hzero : ∀ x : BitVec w, x + -x = 0#w := bv_add_neg_self
  have hre :
      L.A i + L.A (i - 4) + (-S0 (L.A (i - 1)) + -Maj (L.A (i - 1)) (L.A (i - 2)) (L.A (i - 3))) +
        S1 (L.E (i + 4 - 1)) + Ch (L.E (i + 4 - 1)) (L.E (i + 4 - 2)) (L.E (i + 4 - 3)) + R.K (i + 4) + L.W (i + 4) +
        (S0 (L.A (i + 4 - 1)) + Maj (L.A (i + 4 - 1)) (L.A (i + 4 - 2)) (L.A (i + 4 - 3))) +
      (-R.A i + -R.A (i - 4) + (S0 (R.A (i - 1)) + Maj (R.A (i - 1)) (R.A (i - 2)) (R.A (i - 3))) +
        -S1 (R.E (i + 4 - 1)) + -Ch (R.E (i + 4 - 1)) (R.E (i + 4 - 2)) (R.E (i + 4 - 3)) + -R.K (i + 4) + -R.W (i + 4) +
        (-S0 (R.A (i + 4 - 1)) + -Maj (R.A (i + 4 - 1)) (R.A (i + 4 - 2)) (R.A (i + 4 - 3)))) +
      (-L.A i + R.A i) + (-L.A (i - 4) + R.A (i - 4)) +
      (-S0 (L.A (i + 4 - 1)) + S0 (R.A (i + 4 - 1)) +
        (-Maj (L.A (i + 4 - 1)) (L.A (i + 4 - 2)) (L.A (i + 4 - 3)) +
          Maj (R.A (i + 4 - 1)) (R.A (i + 4 - 2)) (R.A (i + 4 - 3)))) +
      (S0 (L.A (i - 1)) + -S0 (R.A (i - 1)) +
        (Maj (L.A (i - 1)) (L.A (i - 2)) (L.A (i - 3)) + -Maj (R.A (i - 1)) (R.A (i - 2)) (R.A (i - 3)))) +
      (-S1 (L.E (i + 4 - 1)) + S1 (R.E (i + 4 - 1))) +
      (-Ch (L.E (i + 4 - 1)) (L.E (i + 4 - 2)) (L.E (i + 4 - 3)) +
        Ch (R.E (i + 4 - 1)) (R.E (i + 4 - 2)) (R.E (i + 4 - 3))) +
      (-L.W (i + 4) + R.W (i + 4)) =
      (L.A i + -L.A i) + (R.A i + -R.A i) +
      (L.A (i - 4) + -L.A (i - 4)) + (R.A (i - 4) + -R.A (i - 4)) +
      (S0 (L.A (i - 1)) + -S0 (L.A (i - 1))) + (S0 (R.A (i - 1)) + -S0 (R.A (i - 1))) +
      (Maj (L.A (i - 1)) (L.A (i - 2)) (L.A (i - 3)) + -Maj (L.A (i - 1)) (L.A (i - 2)) (L.A (i - 3))) +
      (Maj (R.A (i - 1)) (R.A (i - 2)) (R.A (i - 3)) + -Maj (R.A (i - 1)) (R.A (i - 2)) (R.A (i - 3))) +
      (S0 (L.A (i + 4 - 1)) + -S0 (L.A (i + 4 - 1))) + (S0 (R.A (i + 4 - 1)) + -S0 (R.A (i + 4 - 1))) +
      (Maj (L.A (i + 4 - 1)) (L.A (i + 4 - 2)) (L.A (i + 4 - 3)) + -Maj (L.A (i + 4 - 1)) (L.A (i + 4 - 2)) (L.A (i + 4 - 3))) +
      (Maj (R.A (i + 4 - 1)) (R.A (i + 4 - 2)) (R.A (i + 4 - 3)) + -Maj (R.A (i + 4 - 1)) (R.A (i + 4 - 2)) (R.A (i + 4 - 3))) +
      (S1 (L.E (i + 4 - 1)) + -S1 (L.E (i + 4 - 1))) + (S1 (R.E (i + 4 - 1)) + -S1 (R.E (i + 4 - 1))) +
      (Ch (L.E (i + 4 - 1)) (L.E (i + 4 - 2)) (L.E (i + 4 - 3)) + -Ch (L.E (i + 4 - 1)) (L.E (i + 4 - 2)) (L.E (i + 4 - 3))) +
      (Ch (R.E (i + 4 - 1)) (R.E (i + 4 - 2)) (R.E (i + 4 - 3)) + -Ch (R.E (i + 4 - 1)) (R.E (i + 4 - 2)) (R.E (i + 4 - 3))) +
      (R.K (i + 4) + -R.K (i + 4)) + (L.W (i + 4) + -L.W (i + 4)) + (R.W (i + 4) + -R.W (i + 4)) := by
    ac_rfl
  rw [hre]; simp only [hzero, BitVec.add_zero]

/-- **Theorem 3c (`S037a` Automatic Zero-E Collapse, All Widths):**
    Whenever five consecutive `A` words agree (`A[t-4..t]` equal across both lanes, `t ≥ 0`),
    `E[t]` AUTOMATICALLY agrees (`L.E t = R.E t`). -/
theorem zero_a_window_forces_zero_e {w : Nat} {S0 S1 : BitVec w → BitVec w}
    {Ch Maj : BitVec w → BitVec w → BitVec w → BitVec w}
    (L R : Sha2Trace w S0 S1 Ch Maj) (t : Int) (ht : 0 ≤ t)
    (h0 : L.A t = R.A t) (h1 : L.A (t - 1) = R.A (t - 1))
    (h2 : L.A (t - 2) = R.A (t - 2)) (h3 : L.A (t - 3) = R.A (t - 3))
    (h4 : L.A (t - 4) = R.A (t - 4)) :
    L.E t = R.E t := by
  rw [trace_ae_elim L t ht, trace_ae_elim R t ht, h0, h1, h2, h3, h4]

/-- **Theorem 3d (`S037a` Exact `ΔA[10] = ΔE[14] = -ΔW[18]` Cancellation & `ΔE[12] + ΔCh[16] = 0` Law):**
    Under ANY `S037a` zero-A-spine (`A[11..18]` equal across both lanes, shared `K`),
      1. `E[15], E[16], E[17], E[18]` are all automatically equal across both lanes,
      2. `ΔA[10] = ΔE[14] = -ΔW[18]` identically,
      3. If `W[16]` is common (`L.W 16 = R.W 16`), then `ΔE[12] + ΔCh[16] = 0` identically. -/
theorem s037a_collapse_laws {w : Nat} {S0 S1 : BitVec w → BitVec w}
    {Ch Maj : BitVec w → BitVec w → BitVec w → BitVec w}
    (L R : Sha2Trace w S0 S1 Ch Maj) (hK : ∀ t, L.K t = R.K t)
    (hA : ∀ t, 11 ≤ t → t ≤ 18 → L.A t = R.A t) :
    (L.E 15 = R.E 15 ∧ L.E 16 = R.E 16 ∧ L.E 17 = R.E 17 ∧ L.E 18 = R.E 18) ∧
    (L.A 10 - R.A 10 = L.E 14 - R.E 14) ∧
    (L.E 14 - R.E 14 = -(L.W 18 - R.W 18)) ∧
    (L.W 16 = R.W 16 →
      (L.E 12 - R.E 12) +
      (Ch (L.E 15) (L.E 14) (L.E 13) - Ch (R.E 15) (R.E 14) (R.E 13)) = 0#w) := by
  have hE15 : L.E 15 = R.E 15 := zero_a_window_forces_zero_e L R 15 (by omega)
    (hA 15 (by omega) (by omega)) (hA 14 (by omega) (by omega)) (hA 13 (by omega) (by omega))
    (hA 12 (by omega) (by omega)) (hA 11 (by omega) (by omega))
  have hE16 : L.E 16 = R.E 16 := zero_a_window_forces_zero_e L R 16 (by omega)
    (hA 16 (by omega) (by omega)) (hA 15 (by omega) (by omega)) (hA 14 (by omega) (by omega))
    (hA 13 (by omega) (by omega)) (hA 12 (by omega) (by omega))
  have hE17 : L.E 17 = R.E 17 := zero_a_window_forces_zero_e L R 17 (by omega)
    (hA 17 (by omega) (by omega)) (hA 16 (by omega) (by omega)) (hA 15 (by omega) (by omega))
    (hA 14 (by omega) (by omega)) (hA 13 (by omega) (by omega))
  have hE18 : L.E 18 = R.E 18 := zero_a_window_forces_zero_e L R 18 (by omega)
    (hA 18 (by omega) (by omega)) (hA 17 (by omega) (by omega)) (hA 16 (by omega) (by omega))
    (hA 15 (by omega) (by omega)) (hA 14 (by omega) (by omega))
  have hAE14 : L.A 10 - R.A 10 = L.E 14 - R.E 14 := by
    rw [trace_ae_elim L 14 (by omega), trace_ae_elim R 14 (by omega)]
    have h14 := hA 14 (by omega) (by omega)
    have h13 := hA 13 (by omega) (by omega)
    have h12 := hA 12 (by omega) (by omega)
    have h11 := hA 11 (by omega) (by omega)
    change L.A 10 - R.A 10 =
      (L.A 14 + L.A 10 - (S0 (L.A 13) + Maj (L.A 13) (L.A 12) (L.A 11))) -
      (R.A 14 + R.A 10 - (S0 (R.A 13) + Maj (R.A 13) (R.A 12) (R.A 11)))
    rw [h14, h13, h12, h11]
    simp only [bv_sub_eq, bv_neg_add, BitVec.neg_neg]
    have h1 : R.A 14 + L.A 10 + (-S0 (R.A 13) + -Maj (R.A 13) (R.A 12) (R.A 11)) +
        (-R.A 14 + -R.A 10 + (S0 (R.A 13) + Maj (R.A 13) (R.A 12) (R.A 11))) =
        L.A 10 + -R.A 10 + (R.A 14 + -R.A 14) +
        (S0 (R.A 13) + -S0 (R.A 13)) +
        (Maj (R.A 13) (R.A 12) (R.A 11) + -Maj (R.A 13) (R.A 12) (R.A 11)) := by ac_rfl
    rw [h1, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
        BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]
  have hEW18 : L.E 14 - R.E 14 = -(L.W 18 - R.W 18) := by
    have h0 := bv_sub_eq_zero_of_eq hE18
    rw [L.hE 18 (by omega), R.hE 18 (by omega), hK 18] at h0
    have h14 := hA 14 (by omega) (by omega)
    change (L.A 14 + (L.E 14 + S1 (L.E 17) + Ch (L.E 17) (L.E 16) (L.E 15) + R.K 18 + L.W 18)) -
           (R.A 14 + (R.E 14 + S1 (R.E 17) + Ch (R.E 17) (R.E 16) (R.E 15) + R.K 18 + R.W 18)) = 0#w at h0
    rw [h14, hE17, hE16, hE15] at h0
    have hsum : (L.E 14 - R.E 14) + (L.W 18 - R.W 18) = 0#w := by
      rw [← h0]; simp only [bv_sub_eq, bv_neg_add]
      have hx : R.A 14 + (L.E 14 + S1 (R.E 17) + Ch (R.E 17) (R.E 16) (R.E 15) + R.K 18 + L.W 18) +
          (-R.A 14 + (-R.E 14 + -S1 (R.E 17) + -Ch (R.E 17) (R.E 16) (R.E 15) + -R.K 18 + -R.W 18)) =
          L.E 14 + -R.E 14 + (L.W 18 + -R.W 18) +
          (R.A 14 + -R.A 14) + (S1 (R.E 17) + -S1 (R.E 17)) +
          (Ch (R.E 17) (R.E 16) (R.E 15) + -Ch (R.E 17) (R.E 16) (R.E 15)) +
          (R.K 18 + -R.K 18) := by ac_rfl
      rw [hx, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
          BitVec.add_zero, BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]
    apply bv_eq_of_sub_eq_zero
    rw [bv_sub_eq, BitVec.neg_neg]; exact hsum
  refine ⟨⟨hE15, hE16, hE17, hE18⟩, hAE14, hEW18, fun hW16 => ?_⟩
  have h0 := bv_sub_eq_zero_of_eq hE16
  rw [L.hE 16 (by omega), R.hE 16 (by omega), hK 16, hW16] at h0
  have h12 := hA 12 (by omega) (by omega)
  change (L.A 12 + (L.E 12 + S1 (L.E 15) + Ch (L.E 15) (L.E 14) (L.E 13) + R.K 16 + R.W 16)) -
         (R.A 12 + (R.E 12 + S1 (R.E 15) + Ch (R.E 15) (R.E 14) (R.E 13) + R.K 16 + R.W 16)) = 0#w at h0
  rw [h12, hE15] at h0
  rw [hE15, ← h0]; simp only [bv_sub_eq, bv_neg_add]
  have hx : R.A 12 + (L.E 12 + S1 (R.E 15) + Ch (R.E 15) (L.E 14) (L.E 13) + R.K 16 + R.W 16) +
      (-R.A 12 + (-R.E 12 + -S1 (R.E 15) + -Ch (R.E 15) (R.E 14) (R.E 13) + -R.K 16 + -R.W 16)) =
      L.E 12 + -R.E 12 + (Ch (R.E 15) (L.E 14) (L.E 13) + -Ch (R.E 15) (R.E 14) (R.E 13)) +
      (R.A 12 + -R.A 12) + (S1 (R.E 15) + -S1 (R.E 15)) +
      (R.K 16 + -R.K 16) + (R.W 16 + -R.W 16) := by ac_rfl
  rw [hx, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
      BitVec.add_zero, BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]

-- ============================================================================
-- Section 4: Universal 10-Round Cancellation & 3-Bit LSB Obstruction (All Widths `w ≥ 1`)
-- ============================================================================

/-- Bitwise SHA-2 `Ch(e, f, g) = (e &&& f) ^^^ ((~~~e) &&& g)` for arbitrary width `w`. -/
def bwCh {w : Nat} (e f g : BitVec w) : BitVec w := (e &&& f) ^^^ ((~~~e) &&& g)

/-- Bitwise SHA-2 `Maj(a, b, c) = (a &&& b) ^^^ (a &&& c) ^^^ (b &&& c)` for arbitrary width `w`. -/
def bwMaj {w : Nat} (a b c : BitVec w) : BitVec w := (a &&& b) ^^^ (a &&& c) ^^^ (b &&& c)

private theorem lsb_add {w : Nat} (hw : 0 < w) (x y : BitVec w) :
    (x + y).getLsbD 0 = xor (x.getLsbD 0) (y.getLsbD 0) := by
  simp only [BitVec.getLsbD_add, hw, BitVec.carry_zero, Bool.xor_false]

private theorem bool_xor_cancel_left {a b c : Bool} (h : xor a b = xor a c) : b = c := by
  cases a <;> cases b <;> cases c <;> simp_all

private theorem bool_xor_cancel_right {a b c : Bool} (h : xor b a = xor c a) : b = c := by
  cases a <;> cases b <;> cases c <;> simp_all

private theorem lsb_neg {w : Nat} (hw : 0 < w) (x : BitVec w) :
    (-x).getLsbD 0 = x.getLsbD 0 := by
  have h := congrArg (fun z : BitVec w => z.getLsbD 0) (bv_add_neg_self x)
  rw [lsb_add hw] at h
  simp only [BitVec.getLsbD_zero] at h
  cases hx : x.getLsbD 0 <;> cases hn : (-x).getLsbD 0 <;> simp_all

private theorem lsb_sub {w : Nat} (hw : 0 < w) (x y : BitVec w) :
    (x - y).getLsbD 0 = xor (x.getLsbD 0) (y.getLsbD 0) := by
  rw [bv_sub_eq, lsb_add hw, lsb_neg hw]

private theorem lsb_eq_of_sub_lsb_false {w : Nat} (hw : 0 < w) {x y : BitVec w}
    (h : (x - y).getLsbD 0 = false) : x.getLsbD 0 = y.getLsbD 0 := by
  rw [lsb_sub hw] at h
  cases hx : x.getLsbD 0 <;> cases hy : y.getLsbD 0 <;> simp_all

/-- **Theorem 4a (Universal 10-Round Exact Full-Word Laws, All Widths `w`):**
    In ANY 10-round SHA-2 pair starting from equal chaining state `S₀` (`A[-4..-1], E[-4..-1]` equal)
    with `A[2..9]` equal and `E[6..9]` equal across both lanes:
      1. `ΔA[1] = ΔE[5] = -ΔW[9]` identically across all `w` bits,
      2. If `ΔW[9] = 0`, then `ΔA[1] = 0`, `ΔE[5] = 0`, and **`ΔW[0] + ΔW[8] = 0`** (`ΔW[0] = -ΔW[8]`)
         identically across all `w` bits! -/
theorem ten_round_exact_cancellation_laws {w : Nat} {S0 S1 : BitVec w → BitVec w}
    {Ch Maj : BitVec w → BitVec w → BitVec w → BitVec w}
    (L R : Sha2Trace w S0 S1 Ch Maj) (hK : ∀ t, L.K t = R.K t)
    (hS0A : ∀ t, -4 ≤ t → t ≤ -1 → L.A t = R.A t)
    (hS0E : ∀ t, -4 ≤ t → t ≤ -1 → L.E t = R.E t)
    (hA29 : ∀ t, 2 ≤ t → t ≤ 9 → L.A t = R.A t)
    (hE69 : ∀ t, 6 ≤ t → t ≤ 9 → L.E t = R.E t) :
    (L.A 1 - R.A 1 = L.E 5 - R.E 5) ∧
    (L.E 5 - R.E 5 = -(L.W 9 - R.W 9)) ∧
    (L.W 9 = R.W 9 → (L.W 0 - R.W 0) + (L.W 8 - R.W 8) = 0#w) := by
  have hA1E5 : L.A 1 - R.A 1 = L.E 5 - R.E 5 := by
    rw [trace_ae_elim L 5 (by omega), trace_ae_elim R 5 (by omega)]
    have h5 := hA29 5 (by omega) (by omega)
    have h4 := hA29 4 (by omega) (by omega)
    have h3 := hA29 3 (by omega) (by omega)
    have h2 := hA29 2 (by omega) (by omega)
    change L.A 1 - R.A 1 =
      (L.A 5 + L.A 1 - (S0 (L.A 4) + Maj (L.A 4) (L.A 3) (L.A 2))) -
      (R.A 5 + R.A 1 - (S0 (R.A 4) + Maj (R.A 4) (R.A 3) (R.A 2)))
    rw [h5, h4, h3, h2]
    simp only [bv_sub_eq, bv_neg_add, BitVec.neg_neg]
    have h1 : R.A 5 + L.A 1 + (-S0 (R.A 4) + -Maj (R.A 4) (R.A 3) (R.A 2)) +
        (-R.A 5 + -R.A 1 + (S0 (R.A 4) + Maj (R.A 4) (R.A 3) (R.A 2))) =
        L.A 1 + -R.A 1 + (R.A 5 + -R.A 5) +
        (S0 (R.A 4) + -S0 (R.A 4)) +
        (Maj (R.A 4) (R.A 3) (R.A 2) + -Maj (R.A 4) (R.A 3) (R.A 2)) := by ac_rfl
    rw [h1, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
        BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]
  have hE5W9 : L.E 5 - R.E 5 = -(L.W 9 - R.W 9) := by
    have h0 := bv_sub_eq_zero_of_eq (hE69 9 (by omega) (by omega))
    rw [L.hE 9 (by omega), R.hE 9 (by omega), hK 9] at h0
    have hA5 := hA29 5 (by omega) (by omega)
    have hE8 := hE69 8 (by omega) (by omega)
    have hE7 := hE69 7 (by omega) (by omega)
    have hE6 := hE69 6 (by omega) (by omega)
    change (L.A 5 + (L.E 5 + S1 (L.E 8) + Ch (L.E 8) (L.E 7) (L.E 6) + R.K 9 + L.W 9)) -
           (R.A 5 + (R.E 5 + S1 (R.E 8) + Ch (R.E 8) (R.E 7) (R.E 6) + R.K 9 + R.W 9)) = 0#w at h0
    rw [hA5, hE8, hE7, hE6] at h0
    have hsum : (L.E 5 - R.E 5) + (L.W 9 - R.W 9) = 0#w := by
      rw [← h0]; simp only [bv_sub_eq, bv_neg_add]
      have hx : R.A 5 + (L.E 5 + S1 (R.E 8) + Ch (R.E 8) (R.E 7) (R.E 6) + R.K 9 + L.W 9) +
          (-R.A 5 + (-R.E 5 + -S1 (R.E 8) + -Ch (R.E 8) (R.E 7) (R.E 6) + -R.K 9 + -R.W 9)) =
          L.E 5 + -R.E 5 + (L.W 9 + -R.W 9) + (R.A 5 + -R.A 5) +
          (S1 (R.E 8) + -S1 (R.E 8)) +
          (Ch (R.E 8) (R.E 7) (R.E 6) + -Ch (R.E 8) (R.E 7) (R.E 6)) +
          (R.K 9 + -R.K 9) := by ac_rfl
      rw [hx, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
          BitVec.add_zero, BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]
    apply bv_eq_of_sub_eq_zero
    rw [bv_sub_eq, BitVec.neg_neg]; exact hsum
  refine ⟨hA1E5, hE5W9, fun hW9 => ?_⟩
  have hE5 : L.E 5 = R.E 5 := by
    apply bv_eq_of_sub_eq_zero; rw [hE5W9, hW9, BitVec.sub_self, BitVec.neg_zero]
  have hA1 : L.A 1 = R.A 1 := by
    apply bv_eq_of_sub_eq_zero; rw [hA1E5, hE5, BitVec.sub_self]
  have hA0W0 : L.A 0 - R.A 0 = L.W 0 - R.W 0 := by
    rw [L.hA 0 (by omega), R.hA 0 (by omega), hK 0]
    change (L.E (-4) + S1 (L.E (-1)) + Ch (L.E (-1)) (L.E (-2)) (L.E (-3)) + R.K 0 + L.W 0 +
            (S0 (L.A (-1)) + Maj (L.A (-1)) (L.A (-2)) (L.A (-3)))) -
           (R.E (-4) + S1 (R.E (-1)) + Ch (R.E (-1)) (R.E (-2)) (R.E (-3)) + R.K 0 + R.W 0 +
            (S0 (R.A (-1)) + Maj (R.A (-1)) (R.A (-2)) (R.A (-3)))) = L.W 0 - R.W 0
    rw [hS0E (-4) (by omega) (by omega), hS0E (-1) (by omega) (by omega),
        hS0E (-2) (by omega) (by omega), hS0E (-3) (by omega) (by omega),
        hS0A (-1) (by omega) (by omega), hS0A (-2) (by omega) (by omega),
        hS0A (-3) (by omega) (by omega)]
    simp only [bv_sub_eq, bv_neg_add]
    have hx : R.E (-4) + S1 (R.E (-1)) + Ch (R.E (-1)) (R.E (-2)) (R.E (-3)) + R.K 0 + L.W 0 +
        (S0 (R.A (-1)) + Maj (R.A (-1)) (R.A (-2)) (R.A (-3))) +
        (-R.E (-4) + -S1 (R.E (-1)) + -Ch (R.E (-1)) (R.E (-2)) (R.E (-3)) + -R.K 0 + -R.W 0 +
          (-S0 (R.A (-1)) + -Maj (R.A (-1)) (R.A (-2)) (R.A (-3)))) =
        L.W 0 + -R.W 0 + (R.E (-4) + -R.E (-4)) + (S1 (R.E (-1)) + -S1 (R.E (-1))) +
        (Ch (R.E (-1)) (R.E (-2)) (R.E (-3)) + -Ch (R.E (-1)) (R.E (-2)) (R.E (-3))) +
        (R.K 0 + -R.K 0) + (S0 (R.A (-1)) + -S0 (R.A (-1))) +
        (Maj (R.A (-1)) (R.A (-2)) (R.A (-3)) + -Maj (R.A (-1)) (R.A (-2)) (R.A (-3))) := by ac_rfl
    rw [hx, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
        bv_add_neg_self, bv_add_neg_self]
    simp only [BitVec.add_zero]
  have hE4A0 : L.E 4 - R.E 4 = L.A 0 - R.A 0 := by
    rw [trace_ae_elim L 4 (by omega), trace_ae_elim R 4 (by omega)]
    have h4 := hA29 4 (by omega) (by omega)
    have h3 := hA29 3 (by omega) (by omega)
    have h2 := hA29 2 (by omega) (by omega)
    change (L.A 4 + L.A 0 - (S0 (L.A 3) + Maj (L.A 3) (L.A 2) (L.A 1))) -
           (R.A 4 + R.A 0 - (S0 (R.A 3) + Maj (R.A 3) (R.A 2) (R.A 1))) = L.A 0 - R.A 0
    rw [h4, h3, h2, hA1]
    simp only [bv_sub_eq, bv_neg_add, BitVec.neg_neg]
    have hx : R.A 4 + L.A 0 + (-S0 (R.A 3) + -Maj (R.A 3) (R.A 2) (R.A 1)) +
        (-R.A 4 + -R.A 0 + (S0 (R.A 3) + Maj (R.A 3) (R.A 2) (R.A 1))) =
        L.A 0 + -R.A 0 + (R.A 4 + -R.A 4) + (S0 (R.A 3) + -S0 (R.A 3)) +
        (Maj (R.A 3) (R.A 2) (R.A 1) + -Maj (R.A 3) (R.A 2) (R.A 1)) := by ac_rfl
    rw [hx, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
        BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]
  have hE4W8 : (L.E 4 - R.E 4) + (L.W 8 - R.W 8) = 0#w := by
    have h0 := bv_sub_eq_zero_of_eq (hE69 8 (by omega) (by omega))
    rw [L.hE 8 (by omega), R.hE 8 (by omega), hK 8] at h0
    have hA4 := hA29 4 (by omega) (by omega)
    have hE7 := hE69 7 (by omega) (by omega)
    have hE6 := hE69 6 (by omega) (by omega)
    change (L.A 4 + (L.E 4 + S1 (L.E 7) + Ch (L.E 7) (L.E 6) (L.E 5) + R.K 8 + L.W 8)) -
           (R.A 4 + (R.E 4 + S1 (R.E 7) + Ch (R.E 7) (R.E 6) (R.E 5) + R.K 8 + R.W 8)) = 0#w at h0
    rw [hA4, hE7, hE6, hE5] at h0
    rw [← h0]; simp only [bv_sub_eq, bv_neg_add]
    have hx : R.A 4 + (L.E 4 + S1 (R.E 7) + Ch (R.E 7) (R.E 6) (R.E 5) + R.K 8 + L.W 8) +
        (-R.A 4 + (-R.E 4 + -S1 (R.E 7) + -Ch (R.E 7) (R.E 6) (R.E 5) + -R.K 8 + -R.W 8)) =
        L.E 4 + -R.E 4 + (L.W 8 + -R.W 8) + (R.A 4 + -R.A 4) + (S1 (R.E 7) + -S1 (R.E 7)) +
        (Ch (R.E 7) (R.E 6) (R.E 5) + -Ch (R.E 7) (R.E 6) (R.E 5)) + (R.K 8 + -R.K 8) := by ac_rfl
    rw [hx, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
        BitVec.add_zero, BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]
  rw [← hA0W0, ← hE4A0]; exact hE4W8

/-- **Theorem 4b (Universal 3-Bit 10-Round LSB Obstruction — Formalizing the Z3/CaDiCaL UNSAT):**
    For ALL word widths `w ≥ 1` and ANY `S0, S1 : BitVec w → BitVec w` with bitwise `Ch` and `Maj`:
    in ANY 10-round SHA-2 pair starting from equal `S₀` with `A[2..9]` equal and `E[6..9]` equal,
    if bit 0 of `W[8]` and bit 0 of `W[9]` are both equal (`W[8]_0 = '-'` and `W[9]_0 = '-'`,
    EVEN WHEN upper bits of `W[8]` and `W[9]` are active!), then bit 0 of `W[0]` MUST be equal
    (`W[0]_0 = '-'`). Equivalently, `W[0]_0 = 'x'` with `W[8]_0 = W[9]_0 = '-'` is **IMPOSSIBLE**! -/
theorem ten_round_3bit_lsb_obstruction {w : Nat} (hw : 0 < w)
    {S0 S1 : BitVec w → BitVec w}
    (L R : Sha2Trace w S0 S1 bwCh bwMaj) (hK : ∀ t, L.K t = R.K t)
    (hS0A : ∀ t, -4 ≤ t → t ≤ -1 → L.A t = R.A t)
    (hS0E : ∀ t, -4 ≤ t → t ≤ -1 → L.E t = R.E t)
    (hA29 : ∀ t, 2 ≤ t → t ≤ 9 → L.A t = R.A t)
    (hE69 : ∀ t, 6 ≤ t → t ≤ 9 → L.E t = R.E t)
    (hW8_lsb : (L.W 8).getLsbD 0 = (R.W 8).getLsbD 0)
    (hW9_lsb : (L.W 9).getLsbD 0 = (R.W 9).getLsbD 0) :
    (L.W 0).getLsbD 0 = (R.W 0).getLsbD 0 := by
  have ⟨hA1E5, hE5W9, _⟩ := ten_round_exact_cancellation_laws L R hK hS0A hS0E hA29 hE69
  have hE5_lsb : (L.E 5).getLsbD 0 = (R.E 5).getLsbD 0 := by
    apply lsb_eq_of_sub_lsb_false hw
    rw [hE5W9, lsb_neg hw, lsb_sub hw, hW9_lsb, Bool.xor_self]
  have hA1_lsb : (L.A 1).getLsbD 0 = (R.A 1).getLsbD 0 := by
    apply lsb_eq_of_sub_lsb_false hw
    rw [hA1E5, lsb_sub hw, hE5_lsb, Bool.xor_self]
  have hCh8_lsb : (bwCh (L.E 7) (L.E 6) (L.E 5)).getLsbD 0 =
      (bwCh (R.E 7) (R.E 6) (R.E 5)).getLsbD 0 := by
    rw [hE69 7 (by omega) (by omega), hE69 6 (by omega) (by omega)]
    simp only [bwCh, BitVec.getLsbD_xor, BitVec.getLsbD_and, BitVec.getLsbD_not, hE5_lsb]
  have hE4_lsb : (L.E 4).getLsbD 0 = (R.E 4).getLsbD 0 := by
    have h0 := congrArg (fun z : BitVec w => z.getLsbD 0) (hE69 8 (by omega) (by omega))
    rw [L.hE 8 (by omega), R.hE 8 (by omega), hK 8] at h0
    have hA4 := hA29 4 (by omega) (by omega)
    have hE7 := hE69 7 (by omega) (by omega)
    change (L.A 4 + (L.E 4 + S1 (L.E 7) + bwCh (L.E 7) (L.E 6) (L.E 5) + R.K 8 + L.W 8)).getLsbD 0 =
           (R.A 4 + (R.E 4 + S1 (R.E 7) + bwCh (R.E 7) (R.E 6) (R.E 5) + R.K 8 + R.W 8)).getLsbD 0 at h0
    simp only [lsb_add hw] at h0
    rw [hCh8_lsb, hA4, hE7, hW8_lsb] at h0
    exact bool_xor_cancel_right (bool_xor_cancel_right (bool_xor_cancel_right
      (bool_xor_cancel_right (bool_xor_cancel_left h0))))
  have hMaj4_lsb : (bwMaj (L.A 3) (L.A 2) (L.A 1)).getLsbD 0 =
      (bwMaj (R.A 3) (R.A 2) (R.A 1)).getLsbD 0 := by
    rw [hA29 3 (by omega) (by omega), hA29 2 (by omega) (by omega)]
    simp only [bwMaj, BitVec.getLsbD_xor, BitVec.getLsbD_and, hA1_lsb]
  have hA0_lsb : (L.A 0).getLsbD 0 = (R.A 0).getLsbD 0 := by
    have h0 := hE4_lsb
    rw [trace_ae_elim L 4 (by omega), trace_ae_elim R 4 (by omega)] at h0
    have h4 := hA29 4 (by omega) (by omega)
    have h3 := hA29 3 (by omega) (by omega)
    change (L.A 4 + L.A 0 - (S0 (L.A 3) + bwMaj (L.A 3) (L.A 2) (L.A 1))).getLsbD 0 =
           (R.A 4 + R.A 0 - (S0 (R.A 3) + bwMaj (R.A 3) (R.A 2) (R.A 1))).getLsbD 0 at h0
    simp only [lsb_sub hw, lsb_add hw] at h0
    rw [hMaj4_lsb, h4, h3] at h0
    exact bool_xor_cancel_left (bool_xor_cancel_right h0)
  have h0 := hA0_lsb
  rw [L.hA 0 (by omega), R.hA 0 (by omega), hK 0] at h0
  change (L.E (-4) + S1 (L.E (-1)) + bwCh (L.E (-1)) (L.E (-2)) (L.E (-3)) + R.K 0 + L.W 0 +
          (S0 (L.A (-1)) + bwMaj (L.A (-1)) (L.A (-2)) (L.A (-3)))).getLsbD 0 =
         (R.E (-4) + S1 (R.E (-1)) + bwCh (R.E (-1)) (R.E (-2)) (R.E (-3)) + R.K 0 + R.W 0 +
          (S0 (R.A (-1)) + bwMaj (R.A (-1)) (R.A (-2)) (R.A (-3)))).getLsbD 0 at h0
  rw [hS0E (-4) (by omega) (by omega), hS0E (-1) (by omega) (by omega),
      hS0E (-2) (by omega) (by omega), hS0E (-3) (by omega) (by omega),
      hS0A (-1) (by omega) (by omega), hS0A (-2) (by omega) (by omega),
      hS0A (-3) (by omega) (by omega)] at h0
  simp only [lsb_add hw] at h0
  exact bool_xor_cancel_left (bool_xor_cancel_right h0)

#print axioms sha256_s1_inv_left
#print axioms sha256_s1_inv_right
#print axioms sha256_s1_bijective
#print axioms wStep_wBack_right
#print axioms wStep_wBack_left
#print axioms r40_003_stride9_and_q_eliminators
#print axioms r40_003_quotient_gauge_lift_40r
#print axioms trace_ae_elim
#print axioms sha2_elim_e2_identity
#print axioms sha2_dual_e2_identity
#print axioms zero_a_window_forces_zero_e
#print axioms s037a_collapse_laws
#print axioms ten_round_exact_cancellation_laws
#print axioms ten_round_3bit_lsb_obstruction

-- ============================================================================
-- Section 5: Rotated `exactR1` 2-Step (`ae[19] → ae[18]`) Carry-Boundary Obstruction
--            Refuting `A_L[14] = A_R[14]` for All `k ∈ {27, 28, 29, 30, 31}`
-- ============================================================================

/-- FIPS-180-4 SHA-256 state rotation `Σ₀(x) = ROTR²(x) ⊕ ROTR¹³(x) ⊕ ROTR²²(x)`. -/
def sha256_S0 (x : BitVec 32) : BitVec 32 :=
  x.rotateRight 2 ^^^ x.rotateRight 13 ^^^ x.rotateRight 22

private theorem getLsbD_rotateRight_32 (x : BitVec 32) (r i : Nat) (hr : r < 32) (hi : i < 32) :
    (x.rotateRight r).getLsbD i = x.getLsbD ((i + r) % 32) := by
  have hmod : r % 32 = r := Nat.mod_eq_of_lt hr
  simp only [BitVec.getLsbD_rotateRight, hi, hmod, decide_true, Bool.true_and]
  split <;> exact congrArg x.getLsbD (by omega)

private theorem getLsbD_sha256_S0 (x : BitVec 32) (i : Nat) (hi : i < 32) :
    (sha256_S0 x).getLsbD i =
      xor (xor (x.getLsbD ((i + 2) % 32)) (x.getLsbD ((i + 13) % 32)))
          (x.getLsbD ((i + 22) % 32)) := by
  dsimp only [sha256_S0]
  simp only [BitVec.getLsbD_xor]
  rw [getLsbD_rotateRight_32 x 2 i (by omega) hi,
      getLsbD_rotateRight_32 x 13 i (by omega) hi,
      getLsbD_rotateRight_32 x 22 i (by omega) hi]

private theorem carry_eq_of_lowbits_eq {w : Nat} (x₁ y₁ x₂ y₂ : BitVec w) (c : Bool) :
    ∀ n, (∀ j, j < n → x₁.getLsbD j = x₂.getLsbD j) →
         (∀ j, j < n → y₁.getLsbD j = y₂.getLsbD j) →
         BitVec.carry n x₁ y₁ c = BitVec.carry n x₂ y₂ c
  | 0, _, _ => by simp [BitVec.carry_zero]
  | n + 1, hx, hy => by
    rw [BitVec.carry_succ, BitVec.carry_succ,
        hx n (by omega), hy n (by omega),
        carry_eq_of_lowbits_eq x₁ y₁ x₂ y₂ c n
          (fun j hj => hx j (by omega)) (fun j hj => hy j (by omega))]

private theorem getLsbD_add_lt {w : Nat} {i : Nat} (hi : i < w) (x y : BitVec w) :
    (x + y).getLsbD i = xor (xor (x.getLsbD i) (y.getLsbD i)) (BitVec.carry i x y false) := by
  simp only [BitVec.getLsbD_add, hi]
  exact (Bool.xor_assoc _ _ _).symm

private theorem add_lowbits_eq {w : Nat} (n : Nat) (hn : n ≤ w) (x₁ y₁ x₂ y₂ : BitVec w)
    (hx : ∀ j, j < n → x₁.getLsbD j = x₂.getLsbD j)
    (hy : ∀ j, j < n → y₁.getLsbD j = y₂.getLsbD j) :
    ∀ j, j < n → (x₁ + y₁).getLsbD j = (x₂ + y₂).getLsbD j := by
  intro j hj
  have hjw : j < w := by omega
  rw [getLsbD_add_lt hjw, getLsbD_add_lt hjw, hx j hj, hy j hj,
      carry_eq_of_lowbits_eq x₁ y₁ x₂ y₂ false j
        (fun k hk => hx k (by omega)) (fun k hk => hy k (by omega))]

private theorem cancel_add_left_lowbits {w : Nat} :
    ∀ (n : Nat), n ≤ w → ∀ (a₁ b₁ a₂ b₂ : BitVec w),
      (∀ j, j < n → a₁.getLsbD j = a₂.getLsbD j) →
      (∀ j, j < n → (a₁ + b₁).getLsbD j = (a₂ + b₂).getLsbD j) →
      ∀ j, j < n → b₁.getLsbD j = b₂.getLsbD j
  | 0, _, _, _, _, _, _, _, j, hj => by omega
  | n + 1, hn, a₁, b₁, a₂, b₂, ha, hsum, j, hj => by
    have ih : ∀ k, k < n → b₁.getLsbD k = b₂.getLsbD k :=
      cancel_add_left_lowbits n (by omega) a₁ b₁ a₂ b₂
        (fun k hk => ha k (by omega)) (fun k hk => hsum k (by omega))
    by_cases hjn : j < n
    · exact ih j hjn
    · have hjeq : j = n := by omega
      subst hjeq
      have hnw : j < w := by omega
      have h := hsum j (by omega)
      rw [getLsbD_add_lt hnw, getLsbD_add_lt hnw, ha j (by omega),
          carry_eq_of_lowbits_eq a₁ b₁ a₂ b₂ false j
            (fun k hk => ha k (by omega)) ih] at h
      exact bool_xor_cancel_left (bool_xor_cancel_right h)

private theorem add_bit_ne_left_of_lowbits_eq {w : Nat} (m : Nat) (hm : m < w) (x₁ y₁ x₂ y₂ : BitVec w)
    (hx : ∀ j, j < m → x₁.getLsbD j = x₂.getLsbD j)
    (hy : ∀ j, j < m → y₁.getLsbD j = y₂.getLsbD j)
    (hxm : x₁.getLsbD m ≠ x₂.getLsbD m)
    (hym : y₁.getLsbD m = y₂.getLsbD m) :
    (x₁ + y₁).getLsbD m ≠ (x₂ + y₂).getLsbD m := by
  rw [getLsbD_add_lt hm, getLsbD_add_lt hm, hym,
      carry_eq_of_lowbits_eq x₁ y₁ x₂ y₂ false m hx hy]
  intro heq
  exact hxm (bool_xor_cancel_right (bool_xor_cancel_right heq))

private theorem add_bit_ne_right_of_lowbits_eq {w : Nat} (m : Nat) (hm : m < w) (x₁ y₁ x₂ y₂ : BitVec w)
    (hx : ∀ j, j < m → x₁.getLsbD j = x₂.getLsbD j)
    (hy : ∀ j, j < m → y₁.getLsbD j = y₂.getLsbD j)
    (hxm : x₁.getLsbD m = x₂.getLsbD m)
    (hym : y₁.getLsbD m ≠ y₂.getLsbD m) :
    (x₁ + y₁).getLsbD m ≠ (x₂ + y₂).getLsbD m := by
  rw [getLsbD_add_lt hm, getLsbD_add_lt hm, hxm,
      carry_eq_of_lowbits_eq x₁ y₁ x₂ y₂ false m hx hy]
  intro heq
  exact hym (bool_xor_cancel_left (bool_xor_cancel_right heq))

private theorem cancel_add_left_bit_ne {w : Nat} (m : Nat) (hm : m < w) (a₁ b₁ a₂ b₂ : BitVec w)
    (ha : ∀ j, j < m → a₁.getLsbD j = a₂.getLsbD j)
    (hsum : ∀ j, j < m → (a₁ + b₁).getLsbD j = (a₂ + b₂).getLsbD j)
    (ham : a₁.getLsbD m = a₂.getLsbD m)
    (hsumm : (a₁ + b₁).getLsbD m ≠ (a₂ + b₂).getLsbD m) :
    b₁.getLsbD m ≠ b₂.getLsbD m := by
  have hb : ∀ j, j < m → b₁.getLsbD j = b₂.getLsbD j :=
    cancel_add_left_lowbits m (by omega) a₁ b₁ a₂ b₂ ha hsum
  intro hbm
  apply hsumm
  rw [getLsbD_add_lt hm, getLsbD_add_lt hm, ham, hbm,
      carry_eq_of_lowbits_eq a₁ b₁ a₂ b₂ false m ha hb]

private theorem trace_ae_add_eq {w : Nat} {S0 S1 : BitVec w → BitVec w}
    {Ch Maj : BitVec w → BitVec w → BitVec w → BitVec w}
    (T : Sha2Trace w S0 S1 Ch Maj) (t : Int) (ht : 0 ≤ t) :
    T.A t + T.A (t - 4) =
      T.E t + (S0 (T.A (t - 1)) + Maj (T.A (t - 1)) (T.A (t - 2)) (T.A (t - 3))) := by
  rw [trace_ae_elim T t ht, bv_sub_add_cancel]

private theorem getLsbD_bwMaj_eq {w : Nat} (a₁ b₁ c₁ a₂ b₂ c₂ : BitVec w) (j : Nat)
    (ha : a₁.getLsbD j = a₂.getLsbD j)
    (hb : b₁.getLsbD j = b₂.getLsbD j)
    (hc : c₁.getLsbD j = c₂.getLsbD j) :
    (bwMaj a₁ b₁ c₁).getLsbD j = (bwMaj a₂ b₂ c₂).getLsbD j := by
  simp only [bwMaj, BitVec.getLsbD_xor, BitVec.getLsbD_and, ha, hb, hc]

/-- **Theorem 5a (Rotated `exactR1` Step-18 Carry-Boundary Obstruction for `k ∈ {27..31}`):**
    Under the rotated `exactR1` support on `A[16..19]` and `E[18..19]` (for any `27 ≤ k < 32`,
    arbitrary `S1`, `Ch`, `K`, and message schedules `W`), `ae[19]` forces `A[15]` to agree on
    bits `0 .. k-26`, which in `ae[18]` forces bit `k - 27` of `A[14]` to flip across lanes
    (`(L.A 14).getLsbD (k - 27) ≠ (R.A 14).getLsbD (k - 27)`). -/
theorem exact_r1_step18_a14_bit_obstruction
    (k : Nat) (hk_lo : 27 ≤ k) (hk_hi : k < 32)
    {S1 : BitVec 32 → BitVec 32}
    {Ch : BitVec 32 → BitVec 32 → BitVec 32 → BitVec 32}
    (L R : Sha2Trace 32 sha256_S0 S1 Ch bwMaj)
    (hA16_eq : ∀ b, b < 32 → b ≠ k - 13 → (L.A 16).getLsbD b = (R.A 16).getLsbD b)
    (hA17_eq : ∀ b, b < 32 → b ≠ k - 25 → b ≠ k - 22 → b ≠ k - 11 → b ≠ k - 2 → b ≠ k →
      (L.A 17).getLsbD b = (R.A 17).getLsbD b)
    (hA17_act : (L.A 17).getLsbD (k - 25) ≠ (R.A 17).getLsbD (k - 25))
    (hA18_eq : ∀ b, b < 32 → b ≠ k → (L.A 18).getLsbD b = (R.A 18).getLsbD b)
    (hA19_eq : ∀ b, b < 32 → b ≠ k → (L.A 19).getLsbD b = (R.A 19).getLsbD b)
    (hE18_eq : ∀ b, b < 32 → b ≠ k - 25 → b ≠ k - 19 → b ≠ k - 6 → b ≠ k →
      (L.E 18).getLsbD b = (R.E 18).getLsbD b)
    (hE19_eq : ∀ b, b < 32 → b ≠ k → (L.E 19).getLsbD b = (R.E 19).getLsbD b) :
    (L.A 14).getLsbD (k - 27) ≠ (R.A 14).getLsbD (k - 27) := by
  -- Step 1: ae[19] forces A[15] equal across lanes on all bits j < k - 25
  have h19L := trace_ae_add_eq L 19 (by omega)
  have h19R := trace_ae_add_eq R 19 (by omega)
  change L.A 19 + L.A 15 = L.E 19 + (sha256_S0 (L.A 18) + bwMaj (L.A 18) (L.A 17) (L.A 16)) at h19L
  change R.A 19 + R.A 15 = R.E 19 + (sha256_S0 (R.A 18) + bwMaj (R.A 18) (R.A 17) (R.A 16)) at h19R
  have hS0_18_low : ∀ j, j < k - 25 →
      (sha256_S0 (L.A 18)).getLsbD j = (sha256_S0 (R.A 18)).getLsbD j := by
    intro j hj
    rw [getLsbD_sha256_S0 (L.A 18) j (by omega), getLsbD_sha256_S0 (R.A 18) j (by omega),
        hA18_eq ((j + 2) % 32) (by omega) (by omega),
        hA18_eq ((j + 13) % 32) (by omega) (by omega),
        hA18_eq ((j + 22) % 32) (by omega) (by omega)]
  have hMaj_19_low : ∀ j, j < k - 25 →
      (bwMaj (L.A 18) (L.A 17) (L.A 16)).getLsbD j =
      (bwMaj (R.A 18) (R.A 17) (R.A 16)).getLsbD j := by
    intro j hj
    exact getLsbD_bwMaj_eq _ _ _ _ _ _ j
      (hA18_eq j (by omega) (by omega))
      (hA17_eq j (by omega) (by omega) (by omega) (by omega) (by omega) (by omega))
      (hA16_eq j (by omega) (by omega))
  have hT2_19_low := add_lowbits_eq (k - 25) (by omega) _ _ _ _ hS0_18_low hMaj_19_low
  have hRHS_19_low := add_lowbits_eq (k - 25) (by omega) _ _ _ _
    (fun j hj => hE19_eq j (by omega) (by omega)) hT2_19_low
  have hLHS_19_low : ∀ j, j < k - 25 →
      (L.A 19 + L.A 15).getLsbD j = (R.A 19 + R.A 15).getLsbD j := by
    intro j hj; rw [h19L, h19R]; exact hRHS_19_low j hj
  have hA15_low : ∀ j, j < k - 25 → (L.A 15).getLsbD j = (R.A 15).getLsbD j :=
    cancel_add_left_lowbits (k - 25) (by omega) (L.A 19) (L.A 15) (R.A 19) (R.A 15)
      (fun j hj => hA19_eq j (by omega) (by omega)) hLHS_19_low
  -- Step 2: ae[18] forces bit (k - 27) of A[14] to flip across lanes
  have h18L := trace_ae_add_eq L 18 (by omega)
  have h18R := trace_ae_add_eq R 18 (by omega)
  change L.A 18 + L.A 14 = L.E 18 + (sha256_S0 (L.A 17) + bwMaj (L.A 17) (L.A 16) (L.A 15)) at h18L
  change R.A 18 + R.A 14 = R.E 18 + (sha256_S0 (R.A 17) + bwMaj (R.A 17) (R.A 16) (R.A 15)) at h18R
  have hS0_17_low : ∀ j, j < k - 27 →
      (sha256_S0 (L.A 17)).getLsbD j = (sha256_S0 (R.A 17)).getLsbD j := by
    intro j hj
    rw [getLsbD_sha256_S0 (L.A 17) j (by omega), getLsbD_sha256_S0 (R.A 17) j (by omega),
        hA17_eq ((j + 2) % 32) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega),
        hA17_eq ((j + 13) % 32) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega),
        hA17_eq ((j + 22) % 32) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)]
  have hS0_17_flip :
      (sha256_S0 (L.A 17)).getLsbD (k - 27) ≠ (sha256_S0 (R.A 17)).getLsbD (k - 27) := by
    rw [getLsbD_sha256_S0 (L.A 17) (k - 27) (by omega),
        getLsbD_sha256_S0 (R.A 17) (k - 27) (by omega)]
    have htap0 : ((k - 27) + 2) % 32 = k - 25 := by omega
    rw [htap0,
        hA17_eq (((k - 27) + 13) % 32) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega),
        hA17_eq (((k - 27) + 22) % 32) (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)]
    intro heq
    exact hA17_act (bool_xor_cancel_right (bool_xor_cancel_right heq))
  have hMaj_18_le : ∀ j, j ≤ k - 27 →
      (bwMaj (L.A 17) (L.A 16) (L.A 15)).getLsbD j =
      (bwMaj (R.A 17) (R.A 16) (R.A 15)).getLsbD j := by
    intro j hj
    exact getLsbD_bwMaj_eq _ _ _ _ _ _ j
      (hA17_eq j (by omega) (by omega) (by omega) (by omega) (by omega) (by omega))
      (hA16_eq j (by omega) (by omega))
      (hA15_low j (by omega))
  have hT2_18_low := add_lowbits_eq (k - 27) (by omega) _ _ _ _
    hS0_17_low (fun j hj => hMaj_18_le j (by omega))
  have hT2_18_flip := add_bit_ne_left_of_lowbits_eq (k - 27) (by omega) _ _ _ _
    hS0_17_low (fun j hj => hMaj_18_le j (by omega)) hS0_17_flip (hMaj_18_le (k - 27) (by omega))
  have hE18_le : ∀ j, j ≤ k - 27 → (L.E 18).getLsbD j = (R.E 18).getLsbD j :=
    fun j hj => hE18_eq j (by omega) (by omega) (by omega) (by omega) (by omega)
  have hRHS_18_low := add_lowbits_eq (k - 27) (by omega) _ _ _ _
    (fun j hj => hE18_le j (by omega)) hT2_18_low
  have hRHS_18_flip := add_bit_ne_right_of_lowbits_eq (k - 27) (by omega) _ _ _ _
    (fun j hj => hE18_le j (by omega)) hT2_18_low (hE18_le (k - 27) (by omega)) hT2_18_flip
  have hLHS_18_low : ∀ j, j < k - 27 →
      (L.A 18 + L.A 14).getLsbD j = (R.A 18 + R.A 14).getLsbD j := by
    intro j hj; rw [h18L, h18R]; exact hRHS_18_low j hj
  have hLHS_18_flip : (L.A 18 + L.A 14).getLsbD (k - 27) ≠ (R.A 18 + R.A 14).getLsbD (k - 27) := by
    rw [h18L, h18R]; exact hRHS_18_flip
  exact cancel_add_left_bit_ne (k - 27) (by omega) (L.A 18) (L.A 14) (R.A 18) (R.A 14)
    (fun j hj => hA18_eq j (by omega) (by omega)) hLHS_18_low
    (hA18_eq (k - 27) (by omega) (by omega)) hLHS_18_flip

/-- **Corollary 5b (`A_L[14] = A_R[14]` Is Impossible Under Rotated `exactR1` for `k ∈ {27..31}`):** -/
theorem exact_r1_step18_refutes_zero_a14
    (k : Nat) (hk_lo : 27 ≤ k) (hk_hi : k < 32)
    {S1 : BitVec 32 → BitVec 32}
    {Ch : BitVec 32 → BitVec 32 → BitVec 32 → BitVec 32}
    (L R : Sha2Trace 32 sha256_S0 S1 Ch bwMaj)
    (hA16_eq : ∀ b, b < 32 → b ≠ k - 13 → (L.A 16).getLsbD b = (R.A 16).getLsbD b)
    (hA17_eq : ∀ b, b < 32 → b ≠ k - 25 → b ≠ k - 22 → b ≠ k - 11 → b ≠ k - 2 → b ≠ k →
      (L.A 17).getLsbD b = (R.A 17).getLsbD b)
    (hA17_act : (L.A 17).getLsbD (k - 25) ≠ (R.A 17).getLsbD (k - 25))
    (hA18_eq : ∀ b, b < 32 → b ≠ k → (L.A 18).getLsbD b = (R.A 18).getLsbD b)
    (hA19_eq : ∀ b, b < 32 → b ≠ k → (L.A 19).getLsbD b = (R.A 19).getLsbD b)
    (hE18_eq : ∀ b, b < 32 → b ≠ k - 25 → b ≠ k - 19 → b ≠ k - 6 → b ≠ k →
      (L.E 18).getLsbD b = (R.E 18).getLsbD b)
    (hE19_eq : ∀ b, b < 32 → b ≠ k → (L.E 19).getLsbD b = (R.E 19).getLsbD b) :
    L.A 14 ≠ R.A 14 := by
  intro h14
  exact exact_r1_step18_a14_bit_obstruction k hk_lo hk_hi L R
    hA16_eq hA17_eq hA17_act hA18_eq hA19_eq hE18_eq hE19_eq
    (congrArg (fun z : BitVec 32 => z.getLsbD (k - 27)) h14)

#print axioms exact_r1_step18_a14_bit_obstruction
#print axioms exact_r1_step18_refutes_zero_a14

end HashFrontier.Sha256R40
