/-
  PropDAndStep21Obstructions.lean — Pure-Kernel Lean 4 Proofs (0 imports, 0 sorry, 0 native_decide)

  Covers two public, solver-general & shared SHA-256 differential structural results:
    1. Pure propositional 2-step resolution soundness of `shaman`'s `--prop-d` root closure:
       `(¬x ∨ y) ∧ (x ∨ ¬y) ∧ (x ∨ y ∨ z) ∧ (¬x ∨ ¬y ∨ z) → z` (and the `x ≠ y` dual).
    2. Shared `b = 31` Step-21 odd-parity obstruction (`xE_17[0] = 1` unconditionally on
       `dE_20 = -0x06020000` dual-ZC / 1-carry) + Step-19 bit-26 `A_17[26]` coupling.
    3. Shared `b = 30` (`CORE_351`) `A[4..7]` zero-DoF rigidity & `b = 30 vs b = 31`
       bit-30 carry asymmetry.

  Verified cleanly under pure Lean 4 kernel (`lean PropDAndStep21Obstructions.lean`):
    ZERO external imports, ZERO `sorry`, ZERO `native_decide`, ZERO `bv_decide`.
-/

namespace ShamanPropDAndStep21

-- ============================================================================
-- PART 0: Soundness of `shaman --prop-d` 2-Step Propositional XOR Closure
-- ============================================================================

/-- If binary clauses encode `x = y` (`(¬x ∨ y) ∧ (x ∨ ¬y)`), then any pair of
    complementary 3-clauses `(x ∨ y ∨ z)` and `(¬x ∨ ¬y ∨ z)` (e.g., from a
    4-clause XOR gate `d = x ⊕ y` with `z = ¬d`) propositionally implies `z`. -/
theorem prop_d_eq_xor_closure_sound (x y z : Bool)
    (h1 : (!x || y) = true) (h2 : (x || !y) = true)
    (h3 : (x || y || z) = true) (h4 : (!x || !y || z) = true) :
    z = true := by
  cases x <;> cases y <;> cases z <;> simp at h1 h2 h3 h4 ⊢

/-- Dual rule: if binary clauses encode `x ≠ y` (`(x ∨ y) ∧ (¬x ∨ ¬y)`), then
    `(x ∨ ¬y ∨ z)` and `(¬x ∨ y ∨ z)` (e.g., from `d = x ⊕ y` with `z = d`)
    propositionally implies `z`. -/
theorem prop_d_neq_xor_closure_sound (x y z : Bool)
    (h1 : (x || y) = true) (h2 : (!x || !y) = true)
    (h3 : (x || !y || z) = true) (h4 : (!x || y || z) = true) :
    z = true := by
  cases x <;> cases y <;> cases z <;> simp at h1 h2 h3 h4 ⊢

-- ============================================================================
-- SECTION 0: SHA-256 Primitives & Pure-Kernel BitVec Arithmetic Library
-- ============================================================================

def S0 (x : BitVec 32) : BitVec 32 :=
  x.rotateRight 2 ^^^ x.rotateRight 13 ^^^ x.rotateRight 22

def S1 (x : BitVec 32) : BitVec 32 :=
  x.rotateRight 6 ^^^ x.rotateRight 11 ^^^ x.rotateRight 25

def s0 (x : BitVec 32) : BitVec 32 :=
  x.rotateRight 7 ^^^ x.rotateRight 18 ^^^ (x >>> 3)

def s1 (x : BitVec 32) : BitVec 32 :=
  x.rotateRight 17 ^^^ x.rotateRight 19 ^^^ (x >>> 10)

def Ch (e f g : BitVec 32) : BitVec 32 :=
  (e &&& f) ^^^ (~~~e &&& g)

def Maj (a b c : BitVec 32) : BitVec 32 :=
  (a &&& b) ^^^ (a &&& c) ^^^ (b &&& c)

private theorem bv_add_neg_self {w : Nat} (x : BitVec w) : x + -x = 0#w := by
  rw [← BitVec.sub_eq_add_neg, BitVec.sub_self]

private theorem bv_sub_eq_of_add {w : Nat} (a b c : BitVec w) (h : b - a = c) : b = a + c := by
  rw [← h, BitVec.sub_eq_add_neg]
  have hr : a + (b + -a) = b + (a + -a) := by ac_rfl
  rw [hr, bv_add_neg_self, BitVec.add_zero]

private theorem bv_eq_of_sub_eq_zero {w : Nat} (a b : BitVec w) (h : a - b = 0#w) : a = b := by
  have := bv_sub_eq_of_add b a 0#w h
  simpa [BitVec.add_zero] using this

private theorem bv32_one_shl_getLsbD (k i : Nat) (hi : i < 32) :
    (1#32 <<< k).getLsbD i = decide (i = k) := by
  simp only [BitVec.getLsbD_shiftLeft, hi, decide_true, Bool.true_and]
  by_cases hle : k ≤ i
  · simp only [BitVec.getLsbD_one]
    by_cases heq : i = k <;> simp [hle, heq] <;> omega
  · have hne : i ≠ k := by omega
    simp [hle, hne]

private theorem nat_xor_eq_add_of_and_eq_zero : ∀ a b : Nat, a &&& b = 0 → a ^^^ b = a + b := by
  intro a
  induction a using Nat.strongRecOn with
  | ind a ih =>
    intro b hand
    by_cases ha : a = 0
    · subst ha; simp
    · by_cases hb : b = 0
      · subst hb; simp
      · have hdiv_and : (a / 2) &&& (b / 2) = 0 := by
          have h := congrArg (· / 2) hand
          rw [Nat.and_div_two_pow (n := 1)] at h
          simpa using h
        have hmod_and : (a % 2) &&& (b % 2) = 0 := by
          have h := congrArg (· % 2) hand
          rw [Nat.and_mod_two_pow (n := 1)] at h
          simpa using h
        have hrec := ih (a / 2) (Nat.div_lt_self (Nat.pos_of_ne_zero ha) (by omega)) (b / 2) hdiv_and
        have hdiv_xor : (a ^^^ b) / 2 = (a / 2) ^^^ (b / 2) := by
          simpa using (Nat.xor_div_two_pow (a := a) (b := b) (n := 1))
        have hmod_xor : (a ^^^ b) % 2 = (a % 2) ^^^ (b % 2) := by
          simpa using (Nat.xor_mod_two_pow (a := a) (b := b) (n := 1))
        have hbits : (a % 2) ^^^ (b % 2) = a % 2 + b % 2 := by
          have ha2 : a % 2 = 0 ∨ a % 2 = 1 := by omega
          have hb2 : b % 2 = 0 ∨ b % 2 = 1 := by omega
          rcases ha2 with h1 | h1 <;> rcases hb2 with h2 | h2 <;> simp_all
        have hsplit : a ^^^ b = 2 * ((a ^^^ b) / 2) + (a ^^^ b) % 2 := by omega
        rw [hsplit, hdiv_xor, hmod_xor, hrec, hbits]
        omega

private theorem bitvec_add_xor_disjoint {w : Nat} (u c : BitVec w) (h : u &&& c = 0#w) :
    u ^^^ c = u + c := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_xor, BitVec.toNat_add]
  have hnat : u.toNat &&& c.toNat = 0 := by
    have ht := congrArg BitVec.toNat h
    simpa [BitVec.toNat_and] using ht
  have hsum := nat_xor_eq_add_of_and_eq_zero u.toNat c.toNat hnat
  have hlt : (u.toNat ^^^ c.toNat) < 2 ^ w := by
    rw [← BitVec.toNat_xor]; exact (u ^^^ c).isLt
  rw [← hsum, Nat.mod_eq_of_lt hlt]

private theorem bv_two_mul {w : Nat} (x : BitVec w) : 2#w * x = x + x := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_mul, BitVec.toNat_add, BitVec.toNat_ofNat]
  have h2 : 2 % 2 ^ w * x.toNat % 2 ^ w = (2 * x.toNat) % 2 ^ w := by
    rw [Nat.mod_mul_mod]
  rw [h2, Nat.two_mul]

/-- Universal algebraic XOR-to-subtraction identity over `BitVec w`:
    `(x ^^^ m) - x = m - 2 * (x &&& m)`. -/
theorem bv_xor_sub_eq_mask_sub_two_and {w : Nat} (x m : BitVec w) :
    (x ^^^ m) - x = m - 2#w * (x &&& m) := by
  let a := x &&& ~~~m
  let b := x &&& m
  let c := m &&& ~~~x
  have hab_disj : a &&& b = 0#w := by
    apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [a, b, BitVec.getLsbD_and, BitVec.getLsbD_not, BitVec.getLsbD_zero,
               hi, decide_true, Bool.true_and]
    cases x.getLsbD i <;> cases m.getLsbD i <;> rfl
  have hac_disj : a &&& c = 0#w := by
    apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [a, c, BitVec.getLsbD_and, BitVec.getLsbD_not, BitVec.getLsbD_zero,
               hi, decide_true, Bool.true_and]
    cases x.getLsbD i <;> cases m.getLsbD i <;> rfl
  have hbc_disj : b &&& c = 0#w := by
    apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [b, c, BitVec.getLsbD_and, BitVec.getLsbD_not, BitVec.getLsbD_zero,
               hi, decide_true, Bool.true_and]
    cases x.getLsbD i <;> cases m.getLsbD i <;> rfl
  have hx : a ^^^ b = x := by
    apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [a, b, BitVec.getLsbD_xor, BitVec.getLsbD_and, BitVec.getLsbD_not,
               hi, decide_true, Bool.true_and]
    cases x.getLsbD i <;> cases m.getLsbD i <;> rfl
  have hxm : a ^^^ c = x ^^^ m := by
    apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [a, c, BitVec.getLsbD_xor, BitVec.getLsbD_and, BitVec.getLsbD_not,
               hi, decide_true, Bool.true_and]
    cases x.getLsbD i <;> cases m.getLsbD i <;> rfl
  have hm : b ^^^ c = m := by
    apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [b, c, BitVec.getLsbD_xor, BitVec.getLsbD_and, BitVec.getLsbD_not,
               hi, decide_true, Bool.true_and]
    cases x.getLsbD i <;> cases m.getLsbD i <;> rfl
  have hx_add : x = a + b := by rw [← hx, bitvec_add_xor_disjoint a b hab_disj]
  have hxm_add : x ^^^ m = a + c := by rw [← hxm, bitvec_add_xor_disjoint a c hac_disj]
  have hm_add : m = b + c := by rw [← hm, bitvec_add_xor_disjoint b c hbc_disj]
  change (x ^^^ m) - x = m - 2#w * b
  rw [bv_two_mul b, hxm_add, hx_add, hm_add]
  simp only [BitVec.sub_eq_add_neg, BitVec.neg_add]
  have hr1 : a + c + (-a + -b) = c + -b + (a + -a) := by ac_rfl
  have hr2 : b + c + (-b + -b) = c + -b + (b + -b) := by ac_rfl
  rw [hr1, hr2, bv_add_neg_self, bv_add_neg_self]

private theorem bv_xor_eq_iff {w : Nat} (a b c : BitVec w) :
    a ^^^ b = c ↔ a = b ^^^ c := by
  constructor <;> intro h
  · calc a = (a ^^^ b) ^^^ b := by rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
         _ = c ^^^ b := by rw [h]
         _ = b ^^^ c := BitVec.xor_comm c b
  · rw [h, BitVec.xor_comm b c, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

private theorem bv_and_xor_distrib_right {w : Nat} (a b c : BitVec w) :
    (a ^^^ b) &&& c = (a &&& c) ^^^ (b &&& c) := by
  apply BitVec.eq_of_getLsbD_eq; intro i hi
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor]
  cases a.getLsbD i <;> cases b.getLsbD i <;> cases c.getLsbD i <;> rfl

private theorem bv32_rotr_getLsbD (x : BitVec 32) (r i : Nat) (hr : r < 32) (hi : i < 32) :
    (x.rotateRight r).getLsbD i = x.getLsbD ((i + r) % 32) := by
  rw [BitVec.getLsbD_rotateRight]
  have hrm : r % 32 = r := Nat.mod_eq_of_lt hr
  rw [hrm, decide_eq_true hi, Bool.true_and]
  by_cases hlt : i < 32 - r
  · simp only [hlt, ↓reduceIte]
    have hm : (i + r) % 32 = r + i := by omega
    rw [hm]
  · simp only [hlt, ↓reduceIte]
    have hm : (i + r) % 32 = i - (32 - r) := by omega
    rw [hm]

private theorem bv32_getLsbD_false_div_mod (x : BitVec 32) (k : Nat) (h : x.getLsbD k = false) :
    (x.toNat / 2 ^ k) % 2 = 0 := by
  have ht : x.toNat.testBit k = false := h
  rw [Nat.testBit_eq_decide_div_mod_eq, decide_eq_false_iff_not] at ht
  omega

private theorem bv32_rotr_xor (x y : BitVec 32) (k : Nat) :
    (x ^^^ y).rotateRight k = x.rotateRight k ^^^ y.rotateRight k := by
  apply BitVec.eq_of_getLsbD_eq; intro i hi
  simp only [BitVec.getLsbD_rotateRight, BitVec.getLsbD_xor, hi, decide_true, Bool.true_and]
  split <;> rfl

private theorem bv32_ushr_xor (x y : BitVec 32) (k : Nat) :
    (x ^^^ y) >>> k = (x >>> k) ^^^ (y >>> k) := by
  apply BitVec.eq_of_getLsbD_eq; intro i hi
  simp only [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_xor]

theorem S0_xor (x y : BitVec 32) : S0 (x ^^^ y) = S0 x ^^^ S0 y := by
  unfold S0
  rw [bv32_rotr_xor, bv32_rotr_xor, bv32_rotr_xor]
  ac_rfl

theorem S1_xor (x y : BitVec 32) : S1 (x ^^^ y) = S1 x ^^^ S1 y := by
  unfold S1
  rw [bv32_rotr_xor, bv32_rotr_xor, bv32_rotr_xor]
  ac_rfl

theorem s0_xor (x y : BitVec 32) : s0 (x ^^^ y) = s0 x ^^^ s0 y := by
  unfold s0
  rw [bv32_rotr_xor, bv32_rotr_xor, bv32_ushr_xor]
  ac_rfl

private theorem bv32_getLsbD_0_iff (x : BitVec 32) :
    x.getLsbD 0 = decide (x.toNat % 2 = 1) := by
  rw [BitVec.getLsbD, Nat.testBit_zero]

private theorem bv32_add_getLsbD_0 (x y : BitVec 32) :
    (x + y).getLsbD 0 = (x.getLsbD 0 ^^ y.getLsbD 0) := by
  rw [bv32_getLsbD_0_iff, bv32_getLsbD_0_iff, bv32_getLsbD_0_iff, BitVec.toNat_add]
  have hmod : (x.toNat + y.toNat) % 2 ^ 32 % 2 = (x.toNat + y.toNat) % 2 := by
    have : 2 ^ 32 = 2 * 2 ^ 31 := by decide
    omega
  rw [hmod]
  have hx : x.toNat % 2 = 0 ∨ x.toNat % 2 = 1 := by omega
  have hy : y.toNat % 2 = 0 ∨ y.toNat % 2 = 1 := by omega
  rcases hx with hx | hx <;> rcases hy with hy | hy <;> simp [hx, hy] <;> omega

private theorem bv32_sub_getLsbD_0 (x y : BitVec 32) :
    (x - y).getLsbD 0 = (x.getLsbD 0 ^^ y.getLsbD 0) := by
  have h : x = y + (x - y) := bv_sub_eq_of_add y x (x - y) rfl
  have h0 := congrArg (fun v => v.getLsbD 0) h
  rw [bv32_add_getLsbD_0] at h0
  cases hx : x.getLsbD 0 <;> cases hy : y.getLsbD 0 <;> cases hd : (x - y).getLsbD 0 <;>
    rw [hx, hy, hd] at h0 <;> first | rfl | exact Bool.noConfusion h0

private theorem bv32_mod_pow_iff (k : Nat) (_hk : k ≤ 32) (a b : BitVec 32) :
    a.toNat % 2 ^ k = b.toNat % 2 ^ k ↔ ∀ i, i < k → a.getLsbD i = b.getLsbD i := by
  constructor
  · intro h i hi
    have htb := congrArg (fun n => n.testBit i) h
    rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow] at htb
    have hdec : decide (i < k) = true := decide_eq_true hi
    simpa [hdec, BitVec.getLsbD] using htb
  · intro hall
    apply Nat.eq_of_testBit_eq; intro i
    rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
    by_cases hi : i < k
    · have hdec : decide (i < k) = true := decide_eq_true hi
      simpa [hdec, BitVec.getLsbD] using hall i hi
    · have hdec : decide (i < k) = false := decide_eq_false hi
      simp [hdec]

private theorem bv32_add_mod30_eq (a a' b b' : BitVec 32)
    (ha : a.toNat % 2 ^ 30 = a'.toNat % 2 ^ 30) (hb : b.toNat % 2 ^ 30 = b'.toNat % 2 ^ 30) :
    (a + b).toNat % 2 ^ 30 = (a' + b').toNat % 2 ^ 30 := by
  rw [BitVec.toNat_add, BitVec.toNat_add]; omega

private theorem bv32_sub_mod30_eq (a a' b b' : BitVec 32)
    (ha : a.toNat % 2 ^ 30 = a'.toNat % 2 ^ 30) (hb : b.toNat % 2 ^ 30 = b'.toNat % 2 ^ 30) :
    (a - b).toNat % 2 ^ 30 = (a' - b').toNat % 2 ^ 30 := by
  rw [BitVec.toNat_sub, BitVec.toNat_sub]
  have := b.isLt; have := b'.isLt; omega

private theorem bv32_and_3fff_toNat (x : BitVec 32) :
    (x &&& 0x3FFFFFFF#32).toNat = x.toNat % 2 ^ 30 := by
  have hm : (0x3FFFFFFF#32).toNat = 2 ^ 30 - 1 := by decide
  rw [BitVec.toNat_and, hm, Nat.and_two_pow_sub_one_eq_mod]

private theorem bv32_and_7ffff_toNat (a : BitVec 32) :
    (a &&& 0x0007FFFF#32).toNat = a.toNat % 2 ^ 19 := by
  have hm : (0x0007FFFF#32).toNat = 2 ^ 19 - 1 := by decide
  rw [BitVec.toNat_and, hm, Nat.and_two_pow_sub_one_eq_mod]

private theorem bv32_and_3ffff_toNat (a : BitVec 32) :
    (a &&& 0x0003FFFF#32).toNat = a.toNat % 2 ^ 18 := by
  have hm : (0x0003FFFF#32).toNat = 2 ^ 18 - 1 := by decide
  rw [BitVec.toNat_and, hm, Nat.and_two_pow_sub_one_eq_mod]

private theorem bv32_mod19_2mul (A B z z' : BitVec 32)
    (hz : z &&& 0x0003FFFF#32 = z') :
    ((A + (B - 2#32 * z)) &&& 0x0007FFFF#32) = ((A + (B - 2#32 * z')) &&& 0x0007FFFF#32) := by
  have hzn := congrArg BitVec.toNat hz
  rw [bv32_and_3ffff_toNat] at hzn
  have hmul : (2#32 * z).toNat % 2 ^ 19 = (2#32 * z').toNat % 2 ^ 19 := by
    rw [BitVec.toNat_mul, BitVec.toNat_mul]
    have h2n : (2#32).toNat = 2 := by decide
    rw [h2n]; omega
  have hsub : (B - 2#32 * z).toNat % 2 ^ 19 = (B - 2#32 * z').toNat % 2 ^ 19 := by
    rw [BitVec.toNat_sub, BitVec.toNat_sub]
    have := (2#32 * z).isLt; have := (2#32 * z').isLt; omega
  apply BitVec.eq_of_toNat_eq
  rw [bv32_and_7ffff_toNat, bv32_and_7ffff_toNat, BitVec.toNat_add, BitVec.toNat_add]
  omega

private theorem bv32_drop_mod19_term (x d y : BitVec 32)
    (hd : d.toNat % 2 ^ 19 = 0)
    (h : ((x + d + y) &&& 0x01FFFFFF#32) = 0#32) :
    ((x + y) &&& 0x0007FFFF#32) = 0#32 := by
  have hn := congrArg BitVec.toNat h
  have hm25 : (0x01FFFFFF#32).toNat = 2 ^ 25 - 1 := by decide
  rw [BitVec.toNat_and, hm25, Nat.and_two_pow_sub_one_eq_mod, BitVec.toNat_add, BitVec.toNat_add] at hn
  change ((x.toNat + d.toNat) % 2 ^ 32 + y.toNat) % 2 ^ 32 % 2 ^ 25 = 0 at hn
  apply BitVec.eq_of_toNat_eq
  rw [bv32_and_7ffff_toNat, BitVec.toNat_add]
  change (x.toNat + y.toNat) % 2 ^ 32 % 2 ^ 19 = 0
  omega

private theorem bv32_getLsbD_eq_testBit (x : BitVec 32) (i : Nat) :
    x.getLsbD i = x.toNat.testBit i := rfl

-- ============================================================================
-- FAMILY 1: Step-21 Odd-Parity Obstruction
--   (`step21_odd_parity_refutes_bit0_sealed`, `step21_refutes_surgery_0_to_18`)
-- ============================================================================

def D_E20_NEGZ : BitVec 32 := 0xf9fe0000#32   -- -0x06020000 mod 2^32
def D_E19_B31  : BitVec 32 := 0xfff00040#32   -- -2^20 + 2^6 mod 2^32

/-- **Theorem 1A (Exact Low-17 Zero-Mask for `dE20 = -0x06020000`):**
    Because `0xf9fe0000` has all low 17 bits `0..16` equal to 0, for EVERY
    `E20L : BitVec 32`, `xE20 = (E20L + 0xf9fe0000) ^^^ E20L` vanishes identically
    on bits `0..16` (in particular bits `0`, `6`, and `11` are ALWAYS inactive). -/
theorem e20_negZ_lo17_zero (E20L : BitVec 32) :
    ((E20L + D_E20_NEGZ) ^^^ E20L) &&& 0x0001ffff#32 = 0#32 := by
  have hmod : (E20L + D_E20_NEGZ).toNat % 2 ^ 17 = E20L.toNat % 2 ^ 17 := by
    rw [BitVec.toNat_add]
    have hD : D_E20_NEGZ.toNat = 4194172928 := by decide
    have h32 : (2 ^ 32 : Nat) = 2 ^ 17 * 2 ^ 15 := by decide
    have hD17 : D_E20_NEGZ.toNat % 2 ^ 17 = 0 := by decide
    omega
  have hbits := (bv32_mod_pow_iff 17 (by omega) _ _).mp hmod
  apply BitVec.eq_of_getLsbD_eq; intro i hi
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor, BitVec.getLsbD_zero]
  by_cases h17 : i < 17
  · rw [hbits i h17]; simp
  · have hm : (0x0001ffff#32).getLsbD i = false := by
      have : i = 17 ∨ i = 18 ∨ i = 19 ∨ i = 20 ∨ i = 21 ∨ i = 22 ∨ i = 23 ∨ i = 24 ∨
             i = 25 ∨ i = 26 ∨ i = 27 ∨ i = 28 ∨ i = 29 ∨ i = 30 ∨ i = 31 := by omega
      rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                       rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
    rw [hm]; simp

/-- **Theorem 1B (Exact Bit-25 Activation Criterion & 8-Bit Carry-Ripple Floor):**
    For `E20R = E20L + 0xf9fe0000#32` and `xE20 = E20R ^^^ E20L`:
    1. `xE20.getLsbD 25 = true ↔ (E20L &&& 0x01fe0000#32) ≠ 0#32`.
    2. If `xE20.getLsbD 25 = false`, then `xE20 &&& 0x01fe0000#32 = 0x01fe0000#32`
       (all 8 consecutive bits `17..24` are active, forcing `hw(xE20) ≥ 8`). -/
theorem e20_negZ_bit25_iff (E20L : BitVec 32) :
    let xE20 := (E20L + D_E20_NEGZ) ^^^ E20L
    (xE20.getLsbD 25 = true ↔ (E20L &&& 0x01fe0000#32) ≠ 0#32) ∧
    (xE20.getLsbD 25 = false → xE20 &&& 0x01fe0000#32 = 0x01fe0000#32) := by
  dsimp only
  -- Split E20L at bit 17 and bit 25:
  -- Let mid = (E20L.toNat / 2^17) % 2^8 (bits 17..24 of E20L).
  have hmid_zero : (E20L &&& 0x01fe0000#32) = 0#32 ↔ (E20L.toNat / 2 ^ 17) % 2 ^ 8 = 0 := by
    constructor
    · intro h
      apply Nat.eq_of_testBit_eq; intro k
      rw [Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow, Nat.zero_testBit]
      by_cases hk : k < 8
      · have hdec : decide (k < 8) = true := decide_eq_true hk
        rw [hdec, Bool.true_and]
        have hb := congrArg (fun v => v.getLsbD (k + 17)) h
        simp only [BitVec.getLsbD_and, BitVec.getLsbD_zero] at hb
        have hm : (0x01fe0000#32).getLsbD (k + 17) = true := by
          have : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 := by omega
          rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
        rw [hm, Bool.and_true] at hb
        simpa [BitVec.getLsbD, Nat.add_comm] using hb
      · have hdec : decide (k < 8) = false := decide_eq_false hk
        simp [hdec]
    · intro h
      apply BitVec.eq_of_getLsbD_eq; intro i hi
      simp only [BitVec.getLsbD_and, BitVec.getLsbD_zero]
      by_cases hrange : 17 ≤ i ∧ i < 25
      · have htb := congrArg (fun n => n.testBit (i - 17)) h
        rw [Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow, Nat.zero_testBit] at htb
        have hdec : decide (i - 17 < 8) = true := decide_eq_true (by omega)
        have hidx : i - 17 + 17 = i := by omega
        rw [hdec, Bool.true_and, hidx] at htb
        rw [bv32_getLsbD_eq_testBit, htb]; rfl
      · have hm : (0x01fe0000#32).getLsbD i = false := by
          have : i < 17 ∨ (25 ≤ i ∧ i < 32) := by omega
          rcases this with hlo | hhi
          · have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 ∨
                   i = 8 ∨ i = 9 ∨ i = 10 ∨ i = 11 ∨ i = 12 ∨ i = 13 ∨ i = 14 ∨ i = 15 ∨ i = 16 := by omega
            rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                             rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
          · have : i = 25 ∨ i = 26 ∨ i = 27 ∨ i = 28 ∨ i = 29 ∨ i = 30 ∨ i = 31 := by omega
            rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
        rw [hm]; simp
  -- Exact arithmetic at bit 25:
  -- D_E20_NEGZ = 0xf9fe0000 = 124 * 2^25 + 255 * 2^17 (bit 25 of D is 0, bits 17..24 of D are 255!)
  have hbit25 : ((E20L + D_E20_NEGZ) ^^^ E20L).getLsbD 25 =
                decide ((E20L.toNat / 2 ^ 17) % 2 ^ 8 ≠ 0) := by
    rw [BitVec.getLsbD_xor, bv32_getLsbD_eq_testBit, bv32_getLsbD_eq_testBit, BitVec.toNat_add]
    rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
    have hD : D_E20_NEGZ.toNat = 124 * 2 ^ 25 + 255 * 2 ^ 17 := by decide
    have hxlt := E20L.isLt
    by_cases hmz : (E20L.toNat / 2 ^ 17) % 2 ^ 8 = 0
    · have hsum_div : ((E20L.toNat + D_E20_NEGZ.toNat) % 2 ^ 32) / 2 ^ 25 % 2 = E20L.toNat / 2 ^ 25 % 2 := by
        omega
      rw [hsum_div, hmz]
      cases decide (E20L.toNat / 2 ^ 25 % 2 = 1) <;> rfl
    · have hsum_div : ((E20L.toNat + D_E20_NEGZ.toNat) % 2 ^ 32) / 2 ^ 25 % 2 = (E20L.toNat / 2 ^ 25 + 1) % 2 := by
        omega
      rw [hsum_div, decide_eq_true hmz]
      have hhi : E20L.toNat / 2 ^ 25 % 2 = 0 ∨ E20L.toNat / 2 ^ 25 % 2 = 1 := by omega
      rcases hhi with h0 | h1
      · have : (E20L.toNat / 2 ^ 25 + 1) % 2 = 1 := by omega
        simp [h0, this]
      · have : (E20L.toNat / 2 ^ 25 + 1) % 2 = 0 := by omega
        simp [h1, this]
  constructor
  · rw [hbit25]
    constructor
    · intro h heq
      have h0 := hmid_zero.mp heq
      simp [h0] at h
    · intro hne
      have h0 : (E20L.toNat / 2 ^ 17) % 2 ^ 8 ≠ 0 := fun hz => hne (hmid_zero.mpr hz)
      exact decide_eq_true h0
  · intro hf
    rw [hbit25] at hf
    have hmz : (E20L.toNat / 2 ^ 17) % 2 ^ 8 = 0 := by
      by_cases hne : (E20L.toNat / 2 ^ 17) % 2 ^ 8 = 0
      · exact hne
      · rw [decide_eq_true hne] at hf; exact Bool.noConfusion hf
    have he0 : E20L &&& 0x01fe0000#32 = 0#32 := hmid_zero.mpr hmz
    -- Since mid = 0 and D_E20_NEGZ has bits 17..24 = 255 and bits 0..16 = 0,
    -- (E20L + D_E20_NEGZ) has bits 17..24 = 255 while E20L has bits 17..24 = 0!
    have hr_mid : ((E20L + D_E20_NEGZ).toNat / 2 ^ 17) % 2 ^ 8 = 255 := by
      rw [BitVec.toNat_add]
      have hD : D_E20_NEGZ.toNat = 124 * 2 ^ 25 + 255 * 2 ^ 17 := by decide
      have hxlt := E20L.isLt
      omega
    apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor]
    by_cases hrange : 17 ≤ i ∧ i < 25
    · have hm : (0x01fe0000#32).getLsbD i = true := by
        have : i = 17 ∨ i = 18 ∨ i = 19 ∨ i = 20 ∨ i = 21 ∨ i = 22 ∨ i = 23 ∨ i = 24 := by omega
        rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
      have hl0 : E20L.getLsbD i = false := by
        have hb := congrArg (fun v => v.getLsbD i) he0
        simpa [BitVec.getLsbD_and, BitVec.getLsbD_zero, hm] using hb
      have hr1 : (E20L + D_E20_NEGZ).getLsbD i = true := by
        have htb := congrArg (fun n => n.testBit (i - 17)) hr_mid
        rw [Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow] at htb
        have hdec : decide (i - 17 < 8) = true := decide_eq_true (by omega)
        have hidx : i - 17 + 17 = i := by omega
        have h255 : (255 : Nat).testBit (i - 17) = true := by
          have : i - 17 = 0 ∨ i - 17 = 1 ∨ i - 17 = 2 ∨ i - 17 = 3 ∨
                 i - 17 = 4 ∨ i - 17 = 5 ∨ i - 17 = 6 ∨ i - 17 = 7 := by omega
          rcases this with h | h | h | h | h | h | h | h <;> rw [h] <;> decide
        rw [hdec, Bool.true_and, hidx, h255] at htb
        exact htb
      rw [hr1, hl0, hm]; rfl
    · have hm : (0x01fe0000#32).getLsbD i = false := by
        have : i < 17 ∨ (25 ≤ i ∧ i < 32) := by omega
        rcases this with hlo | hhi
        · have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 ∨
                 i = 8 ∨ i = 9 ∨ i = 10 ∨ i = 11 ∨ i = 12 ∨ i = 13 ∨ i = 14 ∨ i = 15 ∨ i = 16 := by omega
          rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                           rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
        · have : i = 25 ∨ i = 26 ∨ i = 27 ∨ i = 28 ∨ i = 29 ∨ i = 30 ∨ i = 31 := by omega
          rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
      rw [hm]; simp

/-- **Theorem 1C (All Dual-ZC and `<= 1`-Carry `E20` Masks Have `xE20[25] = 1`):**
    Every dual-ZC `xE20 ∈ {0x06020000, 0x0a020000}` and all 6 `<= 1`-carry
    `xE20 ∈ {0x06020000, 0x0a020000, 0x06060000, 0x0a060000, 0x0e020000, 0x1a020000}`
    (indeed, every `xE20` not saturating all 8 bits `0x01fe0000#32`) has `xE20[25] = 1`. -/
theorem e20_negZ_dual_zc_and_1carry_have_bit25 (E20L : BitVec 32)
    (hmask : let x := (E20L + D_E20_NEGZ) ^^^ E20L
             x = 0x06020000#32 ∨ x = 0x0a020000#32 ∨
             x = 0x06060000#32 ∨ x = 0x0a060000#32 ∨
             x = 0x0e020000#32 ∨ x = 0x1a020000#32) :
    ((E20L + D_E20_NEGZ) ^^^ E20L).getLsbD 25 = true := by
  dsimp only at hmask
  rcases hmask with h | h | h | h | h | h <;> rw [h] <;> decide

/-- **Theorem 1D (Step-21 Odd-Parity Theorem):**
    For `E20R = E20L + 0xf9fe0000#32` with `xE20[25] = true` (which holds whenever
    `E20L &&& 0x01fe0000#32 ≠ 0#32`, covering all dual-ZC and `<= 1`-carry patterns),
    `dE18 = 0`, and ANY bit-0-inactive `E19` pair `(E19R ^^^ E19L).getLsbD 0 = false`
    (in particular `dE19 = 0xfff00040#32` or any `+-2^20 +- 2^6`):
    1. `(S1 E20R - S1 E20L).getLsbD 0 = true`.
    2. `(Ch E20R E19R E18 - Ch E20L E19L E18).getLsbD 0 = false`.
    3. Step 21 (`(E17R - E17L) + (S1 E20R - S1 E20L) + (Ch E20R E19R E18 - Ch E20L E19L E18) = 0#32`)
       unconditionally forces `dE17` to be **odd** (`(E17R - E17L).getLsbD 0 = true` and
       `(E17R ^^^ E17L).getLsbD 0 = true`). -/
theorem step21_odd_parity_forces_de17_odd
    (E20L E19L E19R E18 E17L E17R : BitVec 32)
    (hb25 : ((E20L + D_E20_NEGZ) ^^^ E20L).getLsbD 25 = true)
    (he19_b0 : (E19R ^^^ E19L).getLsbD 0 = false)
    (hstep21 : (E17R - E17L) + (S1 (E20L + D_E20_NEGZ) - S1 E20L) +
               (Ch (E20L + D_E20_NEGZ) E19R E18 - Ch E20L E19L E18) = 0#32) :
    (S1 (E20L + D_E20_NEGZ) - S1 E20L).getLsbD 0 = true ∧
    (Ch (E20L + D_E20_NEGZ) E19R E18 - Ch E20L E19L E18).getLsbD 0 = false ∧
    (E17R - E17L).getLsbD 0 = true ∧
    (E17R ^^^ E17L).getLsbD 0 = true := by
  let E20R := E20L + D_E20_NEGZ
  let xE20 := E20R ^^^ E20L
  have hlo := e20_negZ_lo17_zero E20L
  have hx0 : xE20.getLsbD 0 = false := by
    have hb := congrArg (fun v => v.getLsbD 0) hlo
    simpa [xE20, E20R, BitVec.getLsbD_and, BitVec.getLsbD_zero] using hb
  have hx6 : xE20.getLsbD 6 = false := by
    have hb := congrArg (fun v => v.getLsbD 6) hlo
    simpa [xE20, E20R, BitVec.getLsbD_and, BitVec.getLsbD_zero] using hb
  have hx11 : xE20.getLsbD 11 = false := by
    have hb := congrArg (fun v => v.getLsbD 11) hlo
    simpa [xE20, E20R, BitVec.getLsbD_and, BitVec.getLsbD_zero] using hb
  have hs1_b0 : (S1 E20R - S1 E20L).getLsbD 0 = true := by
    rw [bv32_sub_getLsbD_0, ← BitVec.getLsbD_xor, ← S1_xor]
    unfold S1
    rw [BitVec.getLsbD_xor, BitVec.getLsbD_xor,
        bv32_rotr_getLsbD _ 6 0 (by omega) (by omega),
        bv32_rotr_getLsbD _ 11 0 (by omega) (by omega),
        bv32_rotr_getLsbD _ 25 0 (by omega) (by omega)]
    change xE20.getLsbD 6 ^^ xE20.getLsbD 11 ^^ xE20.getLsbD 25 = true
    rw [hx6, hx11, hb25]; rfl
  have hch_b0 : (Ch E20R E19R E18 - Ch E20L E19L E18).getLsbD 0 = false := by
    rw [bv32_sub_getLsbD_0]
    simp only [Ch, BitVec.getLsbD_xor, BitVec.getLsbD_and, BitVec.getLsbD_not,
               show (0 : Nat) < 32 by omega, decide_true, Bool.true_and]
    simp only [xE20, BitVec.getLsbD_xor] at hx0
    simp only [BitVec.getLsbD_xor] at he19_b0
    cases h20r : E20R.getLsbD 0 <;> cases h20l : E20L.getLsbD 0 <;>
      cases h19r : E19R.getLsbD 0 <;> cases h19l : E19L.getLsbD 0 <;>
      cases h18 : E18.getLsbD 0 <;> simp_all
  have hsum0 := congrArg (fun v => v.getLsbD 0) hstep21
  rw [bv32_add_getLsbD_0, bv32_add_getLsbD_0, hs1_b0, hch_b0, BitVec.getLsbD_zero] at hsum0
  have hd17_0 : (E17R - E17L).getLsbD 0 = true := by
    cases hd : (E17R - E17L).getLsbD 0 <;> simp_all
  have hx17_0 : (E17R ^^^ E17L).getLsbD 0 = true := by
    rw [BitVec.getLsbD_xor, ← bv32_sub_getLsbD_0]
    exact hd17_0
  exact ⟨hs1_b0, hch_b0, hd17_0, hx17_0⟩

/-- Helper: any `dE19 ∈ {+-2^20 +- 2^6}` (in particular `0xfff00040#32`) has bit 0 inactive. -/
theorem e19_pm20_pm6_bit0_inactive (E19L E19R : BitVec 32)
    (hd19 : E19R - E19L = 0xfff00040#32 ∨ E19R - E19L = 0x00100040#32 ∨
            E19R - E19L = 0x000fffc0#32 ∨ E19R - E19L = 0xffeffec0#32 ∨
            E19R - E19L = 0xffefffc0#32) :
    (E19R ^^^ E19L).getLsbD 0 = false := by
  rw [BitVec.getLsbD_xor, ← bv32_sub_getLsbD_0]
  rcases hd19 with h | h | h | h | h <;> rw [h] <;> decide

/-- **MAIN THEOREM 1 (`step21_odd_parity_refutes_bit0_sealed`):**
    EVERY bit-0-sealed `xE17` mask (`(E17R ^^^ E17L) &&& 1#32 = 0#32`) is UNSAT
    at Step 21 for `dE20 = -0x06020000` (`0xf9fe0000#32`) whenever `xE20[25] = 1`
    (equivalently `E20L &&& 0x01fe0000#32 ≠ 0#32`, covering BOTH dual-ZC and ALL
    `<= 1`-carry `E20` patterns), `dE18 = 0`, and any bit-0-inactive `dE19`
    (such as `dE19 = 0xfff00040#32` or any `+-2^20 +- 2^6`). -/
theorem step21_odd_parity_refutes_bit0_sealed
    (E20L E19L E19R E18 E17L E17R : BitVec 32)
    (hb25 : ((E20L + D_E20_NEGZ) ^^^ E20L).getLsbD 25 = true)
    (he19_b0 : (E19R ^^^ E19L).getLsbD 0 = false)
    (hsealed : (E17R ^^^ E17L) &&& 1#32 = 0#32) :
    (E17R - E17L) + (S1 (E20L + D_E20_NEGZ) - S1 E20L) +
    (Ch (E20L + D_E20_NEGZ) E19R E18 - Ch E20L E19L E18) ≠ 0#32 := by
  intro hstep21
  have ⟨_, _, _, hx17_0⟩ := step21_odd_parity_forces_de17_odd E20L E19L E19R E18 E17L E17R hb25 he19_b0 hstep21
  have hb := congrArg (fun v => v.getLsbD 0) hsealed
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_one, BitVec.getLsbD_zero,
             decide_true, Bool.and_true] at hb
  rw [hx17_0] at hb
  exact Bool.noConfusion hb

/-- **Corollary 1 (`step21_refutes_surgery_0_to_18`):**
    `Surgery 0->18` (`xE17 = 0x010c4840#32`) is unconditionally UNSAT at Step 21
    for `dE20 = 0xf9fe0000#32` (all dual-ZC and `<= 1`-carry `E20`, and all `E20L`
    with `E20L &&& 0x01fe0000#32 ≠ 0#32`) and `dE19 = 0xfff00040#32`. -/
theorem step21_refutes_surgery_0_to_18
    (E20L E19L E19R E18 E17L E17R : BitVec 32)
    (hmid : E20L &&& 0x01fe0000#32 ≠ 0#32)
    (hd19 : E19R - E19L = D_E19_B31)
    (hsurg : E17R ^^^ E17L = 0x010c4840#32) :
    (E17R - E17L) + (S1 (E20L + D_E20_NEGZ) - S1 E20L) +
    (Ch (E20L + D_E20_NEGZ) E19R E18 - Ch E20L E19L E18) ≠ 0#32 := by
  have hb25 : ((E20L + D_E20_NEGZ) ^^^ E20L).getLsbD 25 = true :=
    (e20_negZ_bit25_iff E20L).1.mpr hmid
  have he19 : (E19R ^^^ E19L).getLsbD 0 = false :=
    e19_pm20_pm6_bit0_inactive E19L E19R (Or.inl hd19)
  have hsealed : (E17R ^^^ E17L) &&& 1#32 = 0#32 := by rw [hsurg]; decide
  exact step21_odd_parity_refutes_bit0_sealed E20L E19L E19R E18 E17L E17R hb25 he19 hsealed


-- ============================================================================
-- PART 2: Step-19 Bit-26 A17[26] Coupling (`xA16 = 0x06020000` vs `0x0a020000`)
-- ============================================================================

/-- **Exact Bit-26 Asymmetry Between `xA16 = 0x06020000` and `0x0a020000`:**
    At Step 19 (`dA18 = 0x80000000`, `dA17 = 0`):
    1. When `xA16 = 0x06020000#32` (bit 26 active in `A16`), `Maj(A18, A17, A16R)[26] = Maj(A18, A17, A16L)[26]`
       holds IF AND ONLY IF `A18[26] = A17[26]` (directly coupling `A17[26]` to `A18[26]`).
    2. When `xA16 = 0x0a020000#32` (bit 26 inactive in `A16`), `Maj(A18, A17, A16R)[26] = Maj(A18, A17, A16L)[26]`
       holds IDENTICALLY regardless of `A17[26]`. -/
theorem b31_zcf_bit26_xA16_06_vs_0a (A18 A17 A16L A16R : BitVec 32) :
    (A16R ^^^ A16L = 0x06020000#32 →
      ((Maj (A18 + 0x80000000#32) A17 A16R).getLsbD 26 = (Maj A18 A17 A16L).getLsbD 26 ↔
        A18.getLsbD 26 = A17.getLsbD 26)) ∧
    (A16R ^^^ A16L = 0x0a020000#32 →
      (Maj (A18 + 0x80000000#32) A17 A16R).getLsbD 26 = (Maj A18 A17 A16L).getLsbD 26) := by
  have h18_26 : (A18 + 0x80000000#32).getLsbD 26 = A18.getLsbD 26 := by
    have hmod : (A18 + 0x80000000#32).toNat % 2 ^ 31 = A18.toNat % 2 ^ 31 := by
      rw [BitVec.toNat_add]
      have h8 : (0x80000000#32).toNat = 2 ^ 31 := by decide
      have hlt := A18.isLt; omega
    exact (bv32_mod_pow_iff 31 (by omega) _ _).mp hmod 26 (by omega)
  constructor
  · intro hx
    have h26 : (A16R ^^^ A16L).getLsbD 26 = true := by rw [hx]; decide
    simp only [Maj, BitVec.getLsbD_xor, BitVec.getLsbD_and, h18_26] at h26 ⊢
    revert h26
    cases A18.getLsbD 26 <;> cases A17.getLsbD 26 <;>
      cases A16R.getLsbD 26 <;> cases A16L.getLsbD 26 <;> simp
  · intro hx
    have h26 : (A16R ^^^ A16L).getLsbD 26 = false := by rw [hx]; decide
    simp only [Maj, BitVec.getLsbD_xor, BitVec.getLsbD_and, h18_26] at h26 ⊢
    revert h26
    cases A18.getLsbD 26 <;> cases A17.getLsbD 26 <;>
      cases A16R.getLsbD 26 <;> cases A16L.getLsbD 26 <;> simp

-- ============================================================================

--    `b30_vs_b31_bit30_carry_asymmetry`, `b30_e6_bit30_locks_fib_bit30`)
-- ============================================================================

/-- Exact unmodified FIPS-180-4 SHA-256 step relation at step `r` (`r ≥ 4`):
    there exists `T1` such that
      `A r = T1 + S0 (A (r - 1)) + Maj (A (r - 1)) (A (r - 2)) (A (r - 3))`
      `E r = A (r - 4) + T1`. -/
def FipsStep (A E : Nat → BitVec 32) (r : Nat) : Prop :=
  ∃ T1 : BitVec 32,
    A r = T1 + S0 (A (r - 1)) + Maj (A (r - 1)) (A (r - 2)) (A (r - 3)) ∧
    E r = A (r - 4) + T1

/-- Exact backward `A`-elimination recurrence of unmodified FIPS-180-4 SHA-256:
    `A (r - 4) = E r - A r + S0 (A (r - 1)) + Maj (A (r - 1)) (A (r - 2)) (A (r - 3))`. -/
theorem fips_step_prev_a (A E : Nat → BitVec 32) (r : Nat) (h : FipsStep A E r) :
    A (r - 4) = E r - A r + S0 (A (r - 1)) + Maj (A (r - 1)) (A (r - 2)) (A (r - 3)) := by
  obtain ⟨T1, hA, hE⟩ := h
  rw [hA, hE]
  simp only [BitVec.sub_eq_add_neg, BitVec.neg_add]
  let s := S0 (A (r - 1))
  let m := Maj (A (r - 1)) (A (r - 2)) (A (r - 3))
  have hr : (A (r - 4) + T1) + (-T1 + -s + -m) + s + m =
            A (r - 4) + ((T1 + -T1) + (s + -s) + (m + -m)) := by ac_rfl
  rw [hr, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
      BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]

/-- Exact forward `A`-propagation identity of unmodified FIPS-180-4 SHA-256:
    `A r = E r - A (r - 4) + S0 (A (r - 1)) + Maj (A (r - 1)) (A (r - 2)) (A (r - 3))`. -/
theorem fips_step_fwd_a (A E : Nat → BitVec 32) (r : Nat) (h : FipsStep A E r) :
    A r = E r - A (r - 4) + S0 (A (r - 1)) + Maj (A (r - 1)) (A (r - 2)) (A (r - 3)) := by
  obtain ⟨T1, hA, hE⟩ := h
  rw [hA, hE]
  simp only [BitVec.sub_eq_add_neg]
  let s := S0 (A (r - 1))
  let m := Maj (A (r - 1)) (A (r - 2)) (A (r - 3))
  have hr : (A (r - 4) + T1) + -A (r - 4) + s + m =
            (T1 + s + m) + (A (r - 4) + -A (r - 4)) := by ac_rfl
  rw [hr, bv_add_neg_self, BitVec.add_zero]

/-- **Theorem 5A (Unmodified FIPS-180-4 Zero-DOF Backward Rigidity of `A[4..7]`):**
    In unmodified FIPS-180-4 SHA-256, fixing `(A[8..11], E[8..11])` leaves **0 DOF**
    in `A[4..7]`: any two FIPS-180-4 traces agreeing on `(A[8..11], E[8..11])`
    must have identical `A[7]`, `A[6]`, `A[5]`, and `A[4]`. -/
theorem fips_a4_a7_zero_dof_rigidity
    (A E A' E' : Nat → BitVec 32)
    (hF  : ∀ r, 8 ≤ r → r ≤ 11 → FipsStep A E r)
    (hF' : ∀ r, 8 ≤ r → r ≤ 11 → FipsStep A' E' r)
    (hA  : A' 8 = A 8 ∧ A' 9 = A 9 ∧ A' 10 = A 10 ∧ A' 11 = A 11)
    (hE  : E' 8 = E 8 ∧ E' 9 = E 9 ∧ E' 10 = E 10 ∧ E' 11 = E 11) :
    A' 7 = A 7 ∧ A' 6 = A 6 ∧ A' 5 = A 5 ∧ A' 4 = A 4 := by
  obtain ⟨hA8, hA9, hA10, hA11⟩ := hA
  obtain ⟨hE8, hE9, hE10, hE11⟩ := hE
  have h7 : A' 7 = A 7 := by
    have p  := fips_step_prev_a A E 11 (hF 11 (by omega) (by omega))
    have p' := fips_step_prev_a A' E' 11 (hF' 11 (by omega) (by omega))
    rw [p', p, hA8, hA9, hA10, hA11, hE11]
  have h6 : A' 6 = A 6 := by
    have p  := fips_step_prev_a A E 10 (hF 10 (by omega) (by omega))
    have p' := fips_step_prev_a A' E' 10 (hF' 10 (by omega) (by omega))
    rw [p', p, h7, hA8, hA9, hA10, hE10]
  have h5 : A' 5 = A 5 := by
    have p  := fips_step_prev_a A E 9 (hF 9 (by omega) (by omega))
    have p' := fips_step_prev_a A' E' 9 (hF' 9 (by omega) (by omega))
    rw [p', p, h6, h7, hA8, hA9, hE9]
  have h4 : A' 4 = A 4 := by
    have p  := fips_step_prev_a A E 8 (hF 8 (by omega) (by omega))
    have p' := fips_step_prev_a A' E' 8 (hF' 8 (by omega) (by omega))
    rw [p', p, h5, h6, h7, hA8, hE8]
  exact ⟨h7, h6, h5, h4⟩

-- Concrete verified `CORE_351 W00` baseline constants (from `audit_c351_double_singularity.py`)
def C351_A4  : BitVec 32 := 0xd491068f#32
def C351_A5  : BitVec 32 := 0x5e52d03d#32
def C351_E8  : BitVec 32 := 0x899478a0#32
def C351_W12 : BitVec 32 := 0xe81e9d82#32
def C351_DW11 : BitVec 32 := 0x0601dcd4#32
def C351_DW12 : BitVec 32 := 0xffefe800#32
def C351_DS1_E8 : BitVec 32 := 0x00f7ffe0#32

/-- **MAIN THEOREM 5 (`core351_b30_naive_double_singularity_obstruction`):**
    Formal obstruction proving why naive `A[4..6]` Double-Singularity fails unmodified
    FIPS-180-4 on `CORE_351 (b = 30)`:
    1. **General Impossibility:** For ANY unmodified FIPS-180-4 trace `(A, E)` whose
       base core does not already satisfy Double-Singularity (`A 5 ≠ A 4 ^^^ (1#32 <<< 14)`),
       NO unmodified FIPS-180-4 trace `(A', E')` can simultaneously preserve `(A[8..11], E[8..11])`
       and impose Double-Singularity `A' 5 = A' 4 ^^^ (1#32 <<< 14)`.
    2. **Forward Divergence on `CORE_351 W00`:** On the concrete verified `CORE_351 W00`
       baseline (`A4 = 0xd491068f`, `A5 = 0x5e52d03d`, where `A4 ^^^ A5 = 0x8ac3d6b2 ≠ 0x00004000`),
       imposing Double-Singularity `A' 5 = A' 4 ^^^ (1#32 <<< 14)` while holding `E[8..11]`
       fixed unconditionally perturbs at least one of `A[8], A[9], A[10], A[11]`!
    3. **Exact Step-8 Shift Formula:** Holding `(A[5..7], E[8])` fixed while shifting `A' 4 ≠ A 4`
       forces `A' 8 - A 8 = -(A' 4 - A 4) ≠ 0#32`. -/
theorem core351_b30_naive_double_singularity_obstruction
    (A E A' E' : Nat → BitVec 32)
    (hF  : ∀ r, 8 ≤ r → r ≤ 11 → FipsStep A E r)
    (hF' : ∀ r, 8 ≤ r → r ≤ 11 → FipsStep A' E' r) :
    -- (1) General rigidity obstruction
    (A 5 ≠ A 4 ^^^ (1#32 <<< 14) →
     A' 5 = A' 4 ^^^ (1#32 <<< 14) →
     (E' 8 = E 8 ∧ E' 9 = E 9 ∧ E' 10 = E 10 ∧ E' 11 = E 11) →
     ¬ (A' 8 = A 8 ∧ A' 9 = A 9 ∧ A' 10 = A 10 ∧ A' 11 = A 11)) ∧
    -- (2) Concrete CORE_351 W00 witness
    (A 4 = C351_A4 → A 5 = C351_A5 →
     A' 5 = A' 4 ^^^ (1#32 <<< 14) →
     (E' 8 = E 8 ∧ E' 9 = E 9 ∧ E' 10 = E 10 ∧ E' 11 = E 11) →
     A' 8 ≠ A 8 ∨ A' 9 ≠ A 9 ∨ A' 10 ≠ A 10 ∨ A' 11 ≠ A 11) ∧
    -- (3) Exact Step-8 forward shift law
    (A' 5 = A 5 → A' 6 = A 6 → A' 7 = A 7 → E' 8 = E 8 →
      A' 8 - A 8 = -(A' 4 - A 4)) := by
  have h1 : A 5 ≠ A 4 ^^^ (1#32 <<< 14) →
      A' 5 = A' 4 ^^^ (1#32 <<< 14) →
      (E' 8 = E 8 ∧ E' 9 = E 9 ∧ E' 10 = E 10 ∧ E' 11 = E 11) →
      ¬ (A' 8 = A 8 ∧ A' 9 = A 9 ∧ A' 10 = A 10 ∧ A' 11 = A 11) := by
    intro hne hds hE hA
    have ⟨_, _, h5, h4⟩ := fips_a4_a7_zero_dof_rigidity A E A' E' hF hF' hA hE
    rw [h5, h4] at hds
    exact hne hds
  refine ⟨h1, ?_, ?_⟩
  · intro ha4 ha5 hds hE
    have hne : A 5 ≠ A 4 ^^^ (1#32 <<< 14) := by rw [ha4, ha5]; decide
    have hnot := h1 hne hds hE
    by_cases h8 : A' 8 = A 8
    · by_cases h9 : A' 9 = A 9
      · by_cases h10 : A' 10 = A 10
        · by_cases h11 : A' 11 = A 11
          · exact absurd ⟨h8, h9, h10, h11⟩ hnot
          · exact Or.inr (Or.inr (Or.inr h11))
        · exact Or.inr (Or.inr (Or.inl h10))
      · exact Or.inr (Or.inl h9)
    · exact Or.inl h8
  · intro h5 h6 h7 hE8
    have hf  := fips_step_fwd_a A E 8 (hF 8 (by omega) (by omega))
    have hf' := fips_step_fwd_a A' E' 8 (hF' 8 (by omega) (by omega))
    rw [hf', hf, h5, h6, h7, hE8]
    let X := S0 (A 7) + Maj (A 7) (A 6) (A 5)
    simp only [BitVec.sub_eq_add_neg, BitVec.neg_add, BitVec.neg_neg]
    have hr : (E 8 + -A' 4 + S0 (A 7) + Maj (A 7) (A 6) (A 5)) +
              (-(E 8) + A 4 + -S0 (A 7) + -Maj (A 7) (A 6) (A 5)) =
              (-A' 4 + A 4) + ((E 8 + -E 8) + (S0 (A 7) + -S0 (A 7)) +
                               (Maj (A 7) (A 6) (A 5) + -Maj (A 7) (A 6) (A 5))) := by ac_rfl
    rw [hr, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
        BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]

/-- **Theorem 5B (`CORE_351 W00` `E[8]` Gauge-Shift Obstruction):**
    Even relaxing `E[8]` (while holding `A[5..8]` fixed) via the exact FIPS-180-4
    gauge-shift law `A' 4 - A 4 = E' 8 - E 8`, hitting Double-Singularity
    `A' 4 = A 5 ^^^ (1#32 <<< 14)` on `CORE_351 W00` UNIQUELY forces
    `E' 8 = 0x1356024e#32` and `W' 12 = W 12 - (E' 8 - E 8)`, which violates BOTH:
    1. Step-9 `dS1(E8)`: `S1(E'8 + 0x40000000) - S1(E'8) = 0x00f80020 ≠ 0x00f7ffe0`; AND
    2. Step-12 schedule constraint `ds0(W12) = -dW11`: `0xb5fe0154 ≠ 0xf9fe232c`. -/
theorem core351_e8_gauge_shift_obstruction
    (A E A' E' : Nat → BitVec 32)
    (hF8  : FipsStep A E 8)
    (hF8' : FipsStep A' E' 8)
    (hfix : A' 5 = A 5 ∧ A' 6 = A 6 ∧ A' 7 = A 7 ∧ A' 8 = A 8)
    (hbase : A 4 = C351_A4 ∧ A 5 = C351_A5 ∧ E 8 = C351_E8)
    (hds : A' 4 = A' 5 ^^^ (1#32 <<< 14)) :
    E' 8 = 0x1356024e#32 ∧
    (S1 (E' 8 + 0x40000000#32) - S1 (E' 8)) ≠ C351_DS1_E8 ∧
    let W12' := C351_W12 - (E' 8 - C351_E8)
    (s0 (W12' + C351_DW12) - s0 W12') ≠ -C351_DW11 := by
  have hp  := fips_step_prev_a A E 8 hF8
  have hp' := fips_step_prev_a A' E' 8 hF8'
  obtain ⟨h5, h6, h7, h8⟩ := hfix
  obtain ⟨ha4, ha5, he8⟩ := hbase
  have hshift : A' 4 - A 4 = E' 8 - E 8 := by
    rw [hp', hp, h5, h6, h7, h8]
    simp only [BitVec.sub_eq_add_neg, BitVec.neg_add, BitVec.neg_neg]
    have hr : (E' 8 + -A 8 + S0 (A 7) + Maj (A 7) (A 6) (A 5)) +
              (-E 8 + A 8 + -S0 (A 7) + -Maj (A 7) (A 6) (A 5)) =
              (E' 8 + -E 8) + ((A 8 + -A 8) + (S0 (A 7) + -S0 (A 7)) +
                               (Maj (A 7) (A 6) (A 5) + -Maj (A 7) (A 6) (A 5))) := by ac_rfl
    rw [hr, bv_add_neg_self, bv_add_neg_self, bv_add_neg_self,
        BitVec.add_zero, BitVec.add_zero, BitVec.add_zero]
  have he8' : E' 8 = 0x1356024e#32 := by
    have h1 := bv_sub_eq_of_add (E 8) (E' 8) (A' 4 - A 4) hshift.symm
    rw [h1, hds, h5, ha4, ha5, he8]
    decide
  refine ⟨he8', ?_, ?_⟩
  · rw [he8']; decide
  · dsimp only; rw [he8']; decide

/-- **Theorem 5C (Exact `b = 30` vs `b = 31` Bit-30 Carry Leakage & Sign Asymmetry):**
    Universally over ALL `x : BitVec 32`:
    1. On `b = 31` (`2^31 = 0x80000000#32`): carry-free (`(x + 2^31) ^^^ x = 2^31`)
       and sign-symmetric (`x + 2^31 = x - 2^31`) for EVERY `x` (0 constraints).
    2. On `b = 30` (`CORE_351`):
       - Adding `+2^30 = 0x40000000#32` (`dA8, dE8, dW8`) is carry-free IF AND ONLY IF
         `x[30] = false`; when `x[30] = true`, carry leaks into bit 31
         (`(x + 0x40000000#32) ^^^ x = 0xC0000000#32`, doubling active bits).
       - Adding `-2^30 = 0xC0000000#32` (`dA18, dW10, dW17`) is borrow-free IF AND ONLY IF
         `x[30] = true`; when `x[30] = false`, borrow leaks into bit 31
         (`(x + 0xC0000000#32) ^^^ x = 0xC0000000#32`).
       - Sign symmetry FAILS for EVERY `x`: `x + 0x40000000#32 ≠ x - 0x40000000#32`. -/
theorem b30_vs_b31_bit30_carry_asymmetry (x : BitVec 32) :
    -- (1) b = 31 is unconditionally carry-free & sign-symmetric
    ((x + 0x80000000#32) ^^^ x = 0x80000000#32 ∧ x + 0x80000000#32 = x - 0x80000000#32) ∧
    -- (2) b = 30 (+2^30) is carry-free iff x[30] = false, leaking into bit 31 otherwise
    (((x + 0x40000000#32) ^^^ x = 0x40000000#32 ↔ x.getLsbD 30 = false) ∧
     (x.getLsbD 30 = true → (x + 0x40000000#32) ^^^ x = 0xC0000000#32)) ∧
    -- (3) b = 30 (-2^30) is borrow-free iff x[30] = true, leaking into bit 31 otherwise
    (((x + 0xC0000000#32) ^^^ x = 0x40000000#32 ↔ x.getLsbD 30 = true) ∧
     (x.getLsbD 30 = false → (x + 0xC0000000#32) ^^^ x = 0xC0000000#32)) ∧
    -- (4) b = 30 breaks sign symmetry universally
    (x + 0x40000000#32 ≠ x - 0x40000000#32) := by
  have hmod30 : ∀ d : BitVec 32, d.toNat % 2 ^ 30 = 0 →
      ∀ i, i < 30 → ((x + d) ^^^ x).getLsbD i = false := by
    intro d hd i hi
    have hm : (x + d).toNat % 2 ^ 30 = x.toNat % 2 ^ 30 := by
      rw [BitVec.toNat_add]
      have h1 := x.isLt; have h2 := d.isLt; omega
    have hbit := (bv32_mod_pow_iff 30 (by omega) _ _).mp hm i hi
    simp [BitVec.getLsbD_xor, hbit]
  -- Exact top-2-bit computation for adding d = c * 2^30 (c ∈ {1, 2, 3}):
  have htop2 : ∀ d : BitVec 32, ∀ c : Nat, d.toNat = c * 2 ^ 30 → c < 4 →
      ((x + d) ^^^ x).toNat / 2 ^ 30 = ((x.toNat / 2 ^ 30 + c) % 4) ^^^ (x.toNat / 2 ^ 30) := by
    intro d c hdc hc
    rw [BitVec.toNat_xor, Nat.xor_div_two_pow, BitVec.toNat_add]
    have h1 := x.isLt
    have hdiv : ((x.toNat + d.toNat) % 2 ^ 32) / 2 ^ 30 = (x.toNat / 2 ^ 30 + c) % 4 := by
      omega
    rw [hdiv]
  have hfrom_top2 : ∀ d t : BitVec 32, d.toNat % 2 ^ 30 = 0 → t.toNat % 2 ^ 30 = 0 →
      ((x + d) ^^^ x = t ↔ ((x + d) ^^^ x).toNat / 2 ^ 30 = t.toNat / 2 ^ 30) := by
    intro d t hd ht
    constructor
    · intro h; rw [h]
    · intro hdiv
      apply BitVec.eq_of_toNat_eq
      have hlo : ((x + d) ^^^ x).toNat % 2 ^ 30 = 0 := by
        apply (bv32_mod_pow_iff 30 (by omega) _ 0#32).mpr
        intro i hi; simpa using hmod30 d hd i hi
      omega
  have hx30 : x.getLsbD 30 = decide ((x.toNat / 2 ^ 30) % 2 = 1) := by
    rw [bv32_getLsbD_eq_testBit, Nat.testBit_eq_decide_div_mod_eq]
  have hq_lt : x.toNat / 2 ^ 30 < 4 := by have := x.isLt; omega
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_⟩
  · -- b = 31 carry-free
    rw [hfrom_top2 0x80000000#32 0x80000000#32 (by decide) (by decide)]
    rw [htop2 0x80000000#32 2 (by decide) (by decide)]
    have ht : (0x80000000#32).toNat / 2 ^ 30 = 2 := by decide
    rw [ht]
    have : x.toNat / 2 ^ 30 = 0 ∨ x.toNat / 2 ^ 30 = 1 ∨
           x.toNat / 2 ^ 30 = 2 ∨ x.toNat / 2 ^ 30 = 3 := by omega
    rcases this with h | h | h | h <;> rw [h] <;> decide
  · -- b = 31 sign-symmetric
    have hneg : -(0x80000000#32) = 0x80000000#32 := by decide
    rw [BitVec.sub_eq_add_neg, hneg]
  · -- +2^30 carry-free iff x[30] = false
    rw [hfrom_top2 0x40000000#32 0x40000000#32 (by decide) (by decide)]
    rw [htop2 0x40000000#32 1 (by decide) (by decide), hx30]
    have ht : (0x40000000#32).toNat / 2 ^ 30 = 1 := by decide
    rw [ht]
    have : x.toNat / 2 ^ 30 = 0 ∨ x.toNat / 2 ^ 30 = 1 ∨
           x.toNat / 2 ^ 30 = 2 ∨ x.toNat / 2 ^ 30 = 3 := by omega
    rcases this with h | h | h | h <;> rw [h] <;> decide
  · -- +2^30 with x[30] = true leaks into bit 31 (0xC0000000)
    intro h30
    rw [hx30] at h30
    rw [hfrom_top2 0x40000000#32 0xC0000000#32 (by decide) (by decide)]
    rw [htop2 0x40000000#32 1 (by decide) (by decide)]
    have ht : (0xC0000000#32).toNat / 2 ^ 30 = 3 := by decide
    rw [ht]
    have : x.toNat / 2 ^ 30 = 0 ∨ x.toNat / 2 ^ 30 = 1 ∨
           x.toNat / 2 ^ 30 = 2 ∨ x.toNat / 2 ^ 30 = 3 := by omega
    rcases this with h | h | h | h <;> rw [h] at h30 ⊢ <;> simp_all <;> decide
  · -- -2^30 borrow-free iff x[30] = true
    rw [hfrom_top2 0xC0000000#32 0x40000000#32 (by decide) (by decide)]
    rw [htop2 0xC0000000#32 3 (by decide) (by decide), hx30]
    have ht : (0x40000000#32).toNat / 2 ^ 30 = 1 := by decide
    rw [ht]
    have : x.toNat / 2 ^ 30 = 0 ∨ x.toNat / 2 ^ 30 = 1 ∨
           x.toNat / 2 ^ 30 = 2 ∨ x.toNat / 2 ^ 30 = 3 := by omega
    rcases this with h | h | h | h <;> rw [h] <;> decide
  · -- -2^30 with x[30] = false leaks into bit 31 (0xC0000000)
    intro h30
    rw [hx30] at h30
    rw [hfrom_top2 0xC0000000#32 0xC0000000#32 (by decide) (by decide)]
    rw [htop2 0xC0000000#32 3 (by decide) (by decide)]
    have ht : (0xC0000000#32).toNat / 2 ^ 30 = 3 := by decide
    rw [ht]
    have : x.toNat / 2 ^ 30 = 0 ∨ x.toNat / 2 ^ 30 = 1 ∨
           x.toNat / 2 ^ 30 = 2 ∨ x.toNat / 2 ^ 30 = 3 := by omega
    rcases this with h | h | h | h <;> rw [h] at h30 ⊢ <;> simp_all <;> decide
  · -- Sign asymmetry: x + 0x40000000 ≠ x - 0x40000000
    intro heq
    have hdiff := congrArg (fun t => t - x) heq
    have hL : (x + 0x40000000#32) - x = 0x40000000#32 := by
      simp only [BitVec.sub_eq_add_neg]
      have hr : x + 0x40000000#32 + -x = 0x40000000#32 + (x + -x) := by ac_rfl
      rw [hr, bv_add_neg_self, BitVec.add_zero]
    have hR : (x - 0x40000000#32) - x = -0x40000000#32 := by
      simp only [BitVec.sub_eq_add_neg]
      have hr : x + -0x40000000#32 + -x = -0x40000000#32 + (x + -x) := by ac_rfl
      rw [hr, bv_add_neg_self, BitVec.add_zero]
    rw [hL, hR] at hdiff
    exact absurd hdiff (by decide)

/-- **Theorem 5D (`CORE_351 (b = 30)` Bit-30 `E6` Locking Kills Bit-30 Twin `S15`-Sharing):**
    On `CORE_351 (b = 30)`:
    1. `dE8 = +2^30 = 0x40000000#32` zero-carry forces `E8[30] = false` (by Theorem 5C),
       and `p2_dp33` at `b_top = 30` locks `E6[30] = E7[30]`, where `E6 = A2 + C6`.
    2. Consequently, `Ch(E8, E7, E6)[30] = E7[30]` is fixed, AND for ANY two `A2, A2'`
       sharing the same low-30 bits (`A2 &&& 0x3FFFFFFF#32 = A2' &&& 0x3FFFFFFF#32`) and
       satisfying the `b_top = 30` lock `(A2 + C6)[30] = E7[30] = (A2' + C6)[30]`,
       we MUST have `A2[30] = A2'[30]` AND the exact same bit 30 of
       `fib = Maj(A4, A3, A2) - Ch(E8, E7, E6)` (`fib[30] = fib'[30]`)!
    In contrast, on `b = 31 v6`, `b_top = 31` leaves `A2[30]` completely unlocked,
    enabling BOTH Bit-30 twins `{f0, f0 ^^^ 0x40000000}` to share a single 25-bit `s15`
    call (halving Stage-3/4 cost and shifting `K*` from `3 -> 8`). -/
theorem b30_e6_bit30_locks_fib_bit30
    (A4 A3 C6 E8 E7 A2 A2' : BitVec 32)
    (he8_zc : (E8 + 0x40000000#32) ^^^ E8 = 0x40000000#32)
    (he6_lock  : (A2  + C6).getLsbD 30 = E7.getLsbD 30)
    (he6_lock' : (A2' + C6).getLsbD 30 = E7.getLsbD 30)
    (hlo30 : A2 &&& 0x3FFFFFFF#32 = A2' &&& 0x3FFFFFFF#32) :
    (Ch E8 E7 (A2 + C6)).getLsbD 30 = E7.getLsbD 30 ∧
    A2.getLsbD 30 = A2'.getLsbD 30 ∧
    (Maj A4 A3 A2  - Ch E8 E7 (A2  + C6)).getLsbD 30 =
    (Maj A4 A3 A2' - Ch E8 E7 (A2' + C6)).getLsbD 30 := by
  have he8_30 : E8.getLsbD 30 = false := (b30_vs_b31_bit30_carry_asymmetry E8).2.1.1.mp he8_zc
  have hch30 : (Ch E8 E7 (A2 + C6)).getLsbD 30 = E7.getLsbD 30 := by
    simp only [Ch, BitVec.getLsbD_xor, BitVec.getLsbD_and, BitVec.getLsbD_not,
               show (30 : Nat) < 32 by omega, decide_true, Bool.true_and, he8_30, he6_lock]
    simp
  have hlo30_nat : A2.toNat % 2 ^ 30 = A2'.toNat % 2 ^ 30 := by
    have h := congrArg BitVec.toNat hlo30
    rw [bv32_and_3fff_toNat, bv32_and_3fff_toNat] at h
    exact h
  have ha2_30 : A2.getLsbD 30 = A2'.getLsbD 30 := by
    have hbit30_add : ∀ x : BitVec 32,
        (x + C6).getLsbD 30 = decide ((x.toNat / 2 ^ 30 + C6.toNat / 2 ^ 30 +
                                       (x.toNat % 2 ^ 30 + C6.toNat % 2 ^ 30) / 2 ^ 30) % 2 = 1) := by
      intro x
      rw [bv32_getLsbD_eq_testBit, Nat.testBit_eq_decide_div_mod_eq, BitVec.toNat_add]
      have hx := x.isLt; have hc := C6.isLt
      have hdiv : ((x.toNat + C6.toNat) % 2 ^ 32) / 2 ^ 30 % 2 =
                  (x.toNat / 2 ^ 30 + C6.toNat / 2 ^ 30 +
                   (x.toNat % 2 ^ 30 + C6.toNat % 2 ^ 30) / 2 ^ 30) % 2 := by omega
      rw [hdiv]
    have heq := he6_lock.trans he6_lock'.symm
    rw [hbit30_add A2, hbit30_add A2', hlo30_nat] at heq
    rw [bv32_getLsbD_eq_testBit, bv32_getLsbD_eq_testBit,
        Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
    have h1 : A2.toNat / 2 ^ 30 % 2 = 0 ∨ A2.toNat / 2 ^ 30 % 2 = 1 := by omega
    have h2 : A2'.toNat / 2 ^ 30 % 2 = 0 ∨ A2'.toNat / 2 ^ 30 % 2 = 1 := by omega
    have hneq : ∀ a b c : Nat, a % 2 ≠ b % 2 →
        decide ((a + c) % 2 = 1) ≠ decide ((b + c) % 2 = 1) := by
      intro a b c hne hc
      have hiff : (a + c) % 2 = 1 ↔ (b + c) % 2 = 1 := by
        simpa [decide_eq_decide] using hc
      omega
    rw [Nat.add_assoc, Nat.add_assoc] at heq
    rcases h1 with h1 | h1 <;> rcases h2 with h2 | h2
    · simp [h1, h2]
    · exact absurd heq (hneq _ _ _ (by omega))
    · exact absurd heq (hneq _ _ _ (by omega))
    · simp [h1, h2]
  -- Since A2 and A2' agree on ALL bits 0..30 (including bit 30!), both Maj(A4,A3,A2) and
  -- Ch(E8,E7,A2+C6) agree on ALL bits 0..30, hence their difference agrees on bit 30!
  have ha2_mod31 : A2.toNat % 2 ^ 31 = A2'.toNat % 2 ^ 31 := by
    apply (bv32_mod_pow_iff 31 (by omega) A2 A2').mpr
    intro i hi
    by_cases h30 : i < 30
    · exact (bv32_mod_pow_iff 30 (by omega) A2 A2').mp hlo30_nat i h30
    · have : i = 30 := by omega
      subst this; exact ha2_30
  have he6_mod31 : (A2 + C6).toNat % 2 ^ 31 = (A2' + C6).toNat % 2 ^ 31 := by
    rw [BitVec.toNat_add, BitVec.toNat_add]
    have h1 := A2.isLt; have h2 := A2'.isLt; have h3 := C6.isLt; omega
  have hmaj_mod31 : (Maj A4 A3 A2).toNat % 2 ^ 31 = (Maj A4 A3 A2').toNat % 2 ^ 31 := by
    apply (bv32_mod_pow_iff 31 (by omega) _ _).mpr
    intro i hi
    have hi_eq := (bv32_mod_pow_iff 31 (by omega) _ _).mp ha2_mod31 i hi
    simp only [Maj, BitVec.getLsbD_xor, BitVec.getLsbD_and, hi_eq]
  have hch_mod31 : (Ch E8 E7 (A2 + C6)).toNat % 2 ^ 31 = (Ch E8 E7 (A2' + C6)).toNat % 2 ^ 31 := by
    apply (bv32_mod_pow_iff 31 (by omega) _ _).mpr
    intro i hi
    have hi_eq := (bv32_mod_pow_iff 31 (by omega) _ _).mp he6_mod31 i hi
    simp only [Ch, BitVec.getLsbD_xor, BitVec.getLsbD_and, BitVec.getLsbD_not,
               show i < 32 by omega, decide_true, Bool.true_and, hi_eq]
  have hfib_mod31 :
      (Maj A4 A3 A2 - Ch E8 E7 (A2 + C6)).toNat % 2 ^ 31 =
      (Maj A4 A3 A2' - Ch E8 E7 (A2' + C6)).toNat % 2 ^ 31 := by
    rw [BitVec.toNat_sub, BitVec.toNat_sub]
    have h1 := (Maj A4 A3 A2).isLt; have h2 := (Maj A4 A3 A2').isLt
    have h3 := (Ch E8 E7 (A2 + C6)).isLt; have h4 := (Ch E8 E7 (A2' + C6)).isLt
    omega
  exact ⟨hch30, ha2_30, (bv32_mod_pow_iff 31 (by omega) _ _).mp hfib_mod31 30 (by omega)⟩

end ShamanPropDAndStep21

-- ============================================================================
-- AXIOM AUDIT: ZERO `sorryAx`, ZERO `Lean.ofReduceBool`, ZERO `Lean.trustCompiler`
-- ============================================================================

#print axioms ShamanPropDAndStep21.prop_d_eq_xor_closure_sound
#print axioms ShamanPropDAndStep21.prop_d_neq_xor_closure_sound
#print axioms ShamanPropDAndStep21.step21_odd_parity_forces_de17_odd
#print axioms ShamanPropDAndStep21.step21_odd_parity_refutes_bit0_sealed
#print axioms ShamanPropDAndStep21.b31_zcf_bit26_xA16_06_vs_0a
#print axioms ShamanPropDAndStep21.fips_a4_a7_zero_dof_rigidity
#print axioms ShamanPropDAndStep21.core351_b30_naive_double_singularity_obstruction
#print axioms ShamanPropDAndStep21.core351_e8_gauge_shift_obstruction
#print axioms ShamanPropDAndStep21.b30_vs_b31_bit30_carry_asymmetry
#print axioms ShamanPropDAndStep21.b30_e6_bit30_locks_fib_bit30
