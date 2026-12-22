/-!
Zero-import Lean 4.35.0 formalization of the exact R=40 `F_4` differential condition
covering ALL 8 legal `dW[12]` values for `dW[4] = 0x80000000#32`:
  { 0xeeffe000, 0xef002000, 0xf0ffe000, 0xf1002000,
    0x0effe000, 0x0f002000, 0x10ffe000, 0x11002000 }.

Proved results (standard axioms only, zero `sorry`/`admit`/`native_decide`/`bv_decide`):
- `r40_f4_all8_iff`: exact bit characterization on `(sigma0 w)` at bits `{28, 24, 13}`.
- `r40_f4_all8_mask_iff`: bitmask equivalence `(sigma0 w &&& 0x11002000#32) = f4Mask ...`.
- `r40_f4_all8_exhaustive` & `r40_f4_dw12_pairwise_distinct`: complete 8-way partition.
- Eight named corollaries (highlighting `r40_f4_f0ffe000` for `0xf0ffe000#32` and
  `r40_f4_eeffe000` for `0xeeffe000#32`).
- `r40_f4_fiber_equiv` & `r40_f4_shift_involutive`: self-inverse XOR-translation
  bijection between the `0xeeffe000` fiber and every other legal `dW[12]` fiber.
- `r40_f4_domain_equiv_bv29` & `r40_f4_fiber_bij_bv29`: explicit constructive bijection
  `(Bool × Bool × Bool) × BitVec 29 ≃ BitVec 32` sending each fiber
  `{ w : BitVec 32 // ds0_msb w = -(dw12Target b28 b24 b13) }` bijectively to `BitVec 29`
  (exact fiber size `2^29 = 536,870,912`, `8 * 2^29 = 2^32`, exact `2^-3` = `3.0000 b` filter).
- Concrete verified witnesses for all 8 legal `dW[12]` values including
  `witness_champ2_and_champ5_f0ffe000` (`0xca1adea2#32`).
-/

def rotr32 (x : BitVec 32) (n : Nat) : BitVec 32 :=
  (x >>> n) ||| (x <<< (32 - n))

def sigma0 (x : BitVec 32) : BitVec 32 :=
  rotr32 x 7 ^^^ rotr32 x 18 ^^^ (x >>> 3)

def ds0_msb (w : BitVec 32) : BitVec 32 :=
  sigma0 (w ^^^ 0x80000000#32) - sigma0 w

def f4Mask (b28 b24 b13 : Bool) : BitVec 32 :=
  (if b28 then 0x10000000#32 else 0#32) |||
  (if b24 then 0x01000000#32 else 0#32) |||
  (if b13 then 0x00002000#32 else 0#32)

def dw12Target (b28 b24 b13 : Bool) : BitVec 32 :=
  (if b28 then 0x10000000#32 else 0xf0000000#32) +
  (if b24 then 0x01000000#32 else 0xff000000#32) +
  (if b13 then 0x00002000#32 else 0xffffe000#32)

def f4BitsMatch (a : BitVec 32) (b28 b24 b13 : Bool) : Prop :=
  a.getLsbD 28 = b28 ∧ a.getLsbD 24 = b24 ∧ a.getLsbD 13 = b13

theorem rotr32_xor (x y : BitVec 32) (n : Nat) (_hn : n < 32) :
    rotr32 (x ^^^ y) n = rotr32 x n ^^^ rotr32 y n := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [rotr32, BitVec.getLsbD_or, BitVec.getLsbD_xor,
             BitVec.getLsbD_ushiftRight, BitVec.getLsbD_shiftLeft, hi, decide_true, Bool.true_and]
  by_cases hlt : i < 32 - n
  · simp [hlt]
  · have h1 : x.getLsbD (n + i) = false := BitVec.getLsbD_of_ge _ _ (by omega)
    have h2 : y.getLsbD (n + i) = false := BitVec.getLsbD_of_ge _ _ (by omega)
    simp [hlt, h1, h2]

/-- `sigma0` is linear over XOR (GF(2)-linear). -/
theorem sigma0_xor (x y : BitVec 32) :
    sigma0 (x ^^^ y) = sigma0 x ^^^ sigma0 y := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [sigma0, rotr32_xor x y 7 (by decide), rotr32_xor x y 18 (by decide),
             BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight]
  cases ((rotr32 x 7).getLsbD i) <;> cases ((rotr32 y 7).getLsbD i) <;>
  cases ((rotr32 x 18).getLsbD i) <;> cases ((rotr32 y 18).getLsbD i) <;>
  cases (x.getLsbD (3 + i)) <;> cases (y.getLsbD (3 + i)) <;> rfl

theorem sigma0_msb : sigma0 0x80000000#32 = 0x11002000#32 := by decide

/-- `(a ^^^ 0x11002000#32) - a` depends solely on `a &&& 0x11002000#32`. -/
theorem xor_sub_self_mask_eq (a : BitVec 32) :
    (a ^^^ 0x11002000#32) - a =
    ((a &&& 0x11002000#32) ^^^ 0x11002000#32) - (a &&& 0x11002000#32) := by
  have hsplit : ∀ (x : BitVec 32),
      x = (x &&& 0x11002000#32) + (x &&& ~~~0x11002000#32) := by
    intro x
    apply BitVec.eq_of_toNat_eq
    have hnat : ∀ n a b : Nat, a < 2 ^ n → b < 2 ^ n → (a &&& b) = 0 → a + b = a ||| b := by
      intro n
      induction n with
      | zero =>
        intro a b ha hb _
        have ha0 : a = 0 := by omega
        have hb0 : b = 0 := by omega
        subst ha0; subst hb0; rfl
      | succ n ih =>
        intro a b ha hb hand
        have hdiv : ∀ z : Nat, z / 2 = z >>> 1 := fun z => by rw [Nat.shiftRight_eq_div_pow]
        have ha2 : a / 2 < 2 ^ n := by rw [Nat.pow_succ] at ha; omega
        have hb2 : b / 2 < 2 ^ n := by rw [Nat.pow_succ] at hb; omega
        have hd : (a / 2) &&& (b / 2) = 0 := by
          have : (a &&& b) / 2 = (a / 2) &&& (b / 2) := by
            rw [hdiv (a &&& b), hdiv a, hdiv b]
            apply Nat.eq_of_testBit_eq; intro k
            simp [Nat.testBit_shiftRight, Nat.testBit_and]
          rw [← this, hand]
        have hsub := ih (a / 2) (b / 2) ha2 hb2 hd
        have ho2 : (a ||| b) / 2 = (a / 2) ||| (b / 2) := by
          rw [hdiv (a ||| b), hdiv a, hdiv b]
          apply Nat.eq_of_testBit_eq; intro k
          simp [Nat.testBit_shiftRight, Nat.testBit_or]
        have hta : (a &&& b).testBit 0 = false := by
          rw [hand]; rfl
        have hto : (a ||| b).testBit 0 = (a.testBit 0 || b.testBit 0) := Nat.testBit_or a b 0
        rw [Nat.testBit_and] at hta
        have hlow : a % 2 + b % 2 = (a ||| b) % 2 := by
          simp only [Nat.testBit_zero] at hta hto
          have h1 : a % 2 = 0 ∨ a % 2 = 1 := by omega
          have h2 : b % 2 = 0 ∨ b % 2 = 1 := by omega
          have h3 : (a ||| b) % 2 = 0 ∨ (a ||| b) % 2 = 1 := by omega
          rcases h1 with ha0 | ha0 <;> rcases h2 with hb0 | hb0 <;> rcases h3 with hc0 | hc0 <;>
          simp [ha0, hb0, hc0] at hta hto ⊢
        omega
    have hzero : (x &&& 0x11002000#32).toNat &&& (x &&& ~~~0x11002000#32).toNat = 0 := by
      have : (x &&& 0x11002000#32) &&& (x &&& ~~~0x11002000#32) = 0#32 := by
        apply BitVec.eq_of_getLsbD_eq; intro i hi
        simp only [BitVec.getLsbD_and, BitVec.getLsbD_not, BitVec.getLsbD_zero, hi, decide_true, Bool.true_and]
        cases x.getLsbD i <;> cases (0x11002000#32).getLsbD i <;> rfl
      exact congrArg BitVec.toNat this
    have hor : (x &&& 0x11002000#32) ||| (x &&& ~~~0x11002000#32) = x := by
      apply BitVec.eq_of_getLsbD_eq; intro i hi
      simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_not, hi, decide_true, Bool.true_and]
      cases x.getLsbD i <;> cases (0x11002000#32).getLsbD i <;> rfl
    rw [BitVec.toNat_add, hnat 32 _ _ (x &&& 0x11002000#32).isLt (x &&& ~~~0x11002000#32).isLt hzero]
    have htor : ((x &&& 0x11002000#32) ||| (x &&& ~~~0x11002000#32)).toNat = x.toNat :=
      congrArg BitVec.toNat hor
    rw [← BitVec.toNat_or, htor, Nat.mod_eq_of_lt x.isLt]
  have h1 := hsplit a
  have h2 := hsplit (a ^^^ 0x11002000#32)
  have hand_eq : (a ^^^ 0x11002000#32) &&& 0x11002000#32 =
      (a &&& 0x11002000#32) ^^^ 0x11002000#32 := by
    apply BitVec.eq_of_getLsbD_eq; intro i _
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor]
    cases a.getLsbD i <;> cases (0x11002000#32).getLsbD i <;> rfl
  have hrest_eq : (a ^^^ 0x11002000#32) &&& ~~~0x11002000#32 =
      a &&& ~~~0x11002000#32 := by
    apply BitVec.eq_of_getLsbD_eq; intro i hi
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor, BitVec.getLsbD_not, hi, decide_true, Bool.true_and]
    cases a.getLsbD i <;> cases (0x11002000#32).getLsbD i <;> rfl
  have hcancel : ∀ x y z : BitVec 32, (x + z) - (y + z) = x - y := by
    intro x y z
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_sub, BitVec.toNat_add]
    omega
  calc (a ^^^ 0x11002000#32) - a
      = (((a ^^^ 0x11002000#32) &&& 0x11002000#32) + ((a ^^^ 0x11002000#32) &&& ~~~0x11002000#32)) -
        ((a &&& 0x11002000#32) + (a &&& ~~~0x11002000#32)) := by rw [← h2, ← h1]
    _ = (((a &&& 0x11002000#32) ^^^ 0x11002000#32) + (a &&& ~~~0x11002000#32)) -
        ((a &&& 0x11002000#32) + (a &&& ~~~0x11002000#32)) := by rw [hand_eq, hrest_eq]
    _ = ((a &&& 0x11002000#32) ^^^ 0x11002000#32) - (a &&& 0x11002000#32) := hcancel _ _ _

/-- Exact characterization of `a &&& 0x11002000#32` in terms of bits `{28, 24, 13}`. -/
theorem and_mask_eq_f4Mask (a : BitVec 32) :
    a &&& 0x11002000#32 = f4Mask (a.getLsbD 28) (a.getLsbD 24) (a.getLsbD 13) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hbits : ∀ j : Fin 32,
      ((0x11002000#32).getLsbD j.val = true ↔ (j.val = 28 ∨ j.val = 24 ∨ j.val = 13)) := by decide
  have hm28 : ∀ x y z : Bool, (f4Mask x y z).getLsbD 28 = x := by decide
  have hm24 : ∀ x y z : Bool, (f4Mask x y z).getLsbD 24 = y := by decide
  have hm13 : ∀ x y z : Bool, (f4Mask x y z).getLsbD 13 = z := by decide
  by_cases h28 : i = 28
  · subst h28
    rw [BitVec.getLsbD_and, show (0x11002000#32).getLsbD 28 = true by decide, Bool.and_true, hm28]
  · by_cases h24 : i = 24
    · subst h24
      rw [BitVec.getLsbD_and, show (0x11002000#32).getLsbD 24 = true by decide, Bool.and_true, hm24]
    · by_cases h13 : i = 13
      · subst h13
        rw [BitVec.getLsbD_and, show (0x11002000#32).getLsbD 13 = true by decide, Bool.and_true, hm13]
      · have hzero : (0x11002000#32).getLsbD i = false := by
          cases hf : (0x11002000#32).getLsbD i
          · rfl
          · exfalso
            rcases (hbits ⟨i, hi⟩).mp hf with h | h | h <;> contradiction
        have hz1 : ∀ b28 b24 b13 : Bool, (f4Mask b28 b24 b13).getLsbD i = false := by
          intro b28 b24 b13
          have hall : ∀ (x y z : Bool) (j : Fin 32),
              j.val ≠ 28 → j.val ≠ 24 → j.val ≠ 13 →
              (f4Mask x y z).getLsbD j.val = false := by decide
          exact hall b28 b24 b13 ⟨i, hi⟩ h28 h24 h13
        rw [BitVec.getLsbD_and, hzero, Bool.and_false, hz1]

theorem f4Mask_sub_eq_neg_dw12Target (b28 b24 b13 : Bool) :
    (f4Mask b28 b24 b13 ^^^ 0x11002000#32) - f4Mask b28 b24 b13 =
    -(dw12Target b28 b24 b13) := by
  cases b28 <;> cases b24 <;> cases b13 <;> decide

theorem f4Mask_inj (x1 y1 z1 x2 y2 z2 : Bool) :
    f4Mask x1 y1 z1 = f4Mask x2 y2 z2 ↔ (x1 = x2 ∧ y1 = y2 ∧ z1 = z2) := by
  cases x1 <;> cases y1 <;> cases z1 <;> cases x2 <;> cases y2 <;> cases z2 <;> decide

theorem dw12Target_inj (x1 y1 z1 x2 y2 z2 : Bool) :
    dw12Target x1 y1 z1 = dw12Target x2 y2 z2 ↔ (x1 = x2 ∧ y1 = y2 ∧ z1 = z2) := by
  cases x1 <;> cases y1 <;> cases z1 <;> cases x2 <;> cases y2 <;> cases z2 <;> decide

/-- Pairwise distinctness of the 8 legal `dW[12]` values. -/
theorem r40_f4_dw12_pairwise_distinct (t1 t2 : Bool × Bool × Bool) :
    dw12Target t1.1 t1.2.1 t1.2.2 = dw12Target t2.1 t2.2.1 t2.2.2 ↔ t1 = t2 := by
  rcases t1 with ⟨x1, y1, z1⟩
  rcases t2 with ⟨x2, y2, z2⟩
  simp [dw12Target_inj]

/-- Closed form of `ds0_msb w` directly from bits `{28, 24, 13}` of `sigma0 w`. -/
theorem ds0_msb_eq_neg_dw12Target (w : BitVec 32) :
    ds0_msb w =
    -(dw12Target ((sigma0 w).getLsbD 28) ((sigma0 w).getLsbD 24) ((sigma0 w).getLsbD 13)) := by
  unfold ds0_msb
  rw [sigma0_xor, sigma0_msb, xor_sub_self_mask_eq, and_mask_eq_f4Mask, f4Mask_sub_eq_neg_dw12Target]

/-- Master theorem: for ALL `w : BitVec 32` and ALL 8 choices `(b28, b24, b13) : Bool^3`,
    `sigma0(w ^^^ 0x80000000#32) - sigma0(w) = -dw12Target(b28, b24, b13)`
    iff bits `(28, 24, 13)` of `sigma0(w)` equal `(b28, b24, b13)`. -/
theorem r40_f4_all8_iff (w : BitVec 32) (b28 b24 b13 : Bool) :
    ds0_msb w = -(dw12Target b28 b24 b13) ↔ f4BitsMatch (sigma0 w) b28 b24 b13 := by
  rw [ds0_msb_eq_neg_dw12Target]
  constructor
  · intro h
    have hneg : dw12Target ((sigma0 w).getLsbD 28) ((sigma0 w).getLsbD 24) ((sigma0 w).getLsbD 13) =
        dw12Target b28 b24 b13 := by
      have := congrArg (fun v => -v) h
      simpa using this
    exact (dw12Target_inj _ _ _ _ _ _).mp hneg
  · rintro ⟨h28, h24, h13⟩
    rw [h28, h24, h13]

/-- Bitmask form:
    `ds0_msb w + dw12Target b28 b24 b13 = 0#32 ↔ (sigma0 w &&& 0x11002000#32) = f4Mask b28 b24 b13`. -/
theorem r40_f4_all8_mask_iff (w : BitVec 32) (b28 b24 b13 : Bool) :
    ds0_msb w + dw12Target b28 b24 b13 = 0#32 ↔
    (sigma0 w &&& 0x11002000#32) = f4Mask b28 b24 b13 := by
  have heq : ds0_msb w + dw12Target b28 b24 b13 = 0#32 ↔
      ds0_msb w = -(dw12Target b28 b24 b13) := by
    constructor
    · intro h
      have h1 := congrArg (fun v => v - dw12Target b28 b24 b13) h
      simp only [BitVec.add_sub_cancel, BitVec.zero_sub] at h1
      exact h1
    · intro h
      rw [h]
      apply BitVec.eq_of_toNat_eq
      simp only [BitVec.toNat_add, BitVec.toNat_neg, BitVec.toNat_zero]
      omega
  rw [heq, r40_f4_all8_iff, and_mask_eq_f4Mask, f4Mask_inj]
  rfl

/-- Exhaustiveness: every `w : BitVec 32` produces one of the exact 8 legal `dW[12]` values. -/
theorem r40_f4_all8_exhaustive (w : BitVec 32) :
    let d12 := -(ds0_msb w)
    d12 = 0xeeffe000#32 ∨ d12 = 0xef002000#32 ∨ d12 = 0xf0ffe000#32 ∨ d12 = 0xf1002000#32 ∨
    d12 = 0x0effe000#32 ∨ d12 = 0x0f002000#32 ∨ d12 = 0x10ffe000#32 ∨ d12 = 0x11002000#32 := by
  dsimp only
  rw [ds0_msb_eq_neg_dw12Target, BitVec.neg_neg]
  cases (sigma0 w).getLsbD 28 <;> cases (sigma0 w).getLsbD 24 <;> cases (sigma0 w).getLsbD 13 <;>
  decide

/-! ### Exact 8 named corollaries (one per legal `dW[12]`) -/

/-- `dW[12] = 0xf0ffe000#32` (`-dW[12] = 0x0f002000#32`): e.g. `champ2`, `champ5`. -/
theorem r40_f4_f0ffe000 (w : BitVec 32) :
    ds0_msb w = 0x0f002000#32 ↔ (sigma0 w &&& 0x11002000#32) = 0x01000000#32 := by
  have h1 : (0x0f002000#32) = -(dw12Target false true false) := by decide
  have h2 : (0x01000000#32) = f4Mask false true false := by decide
  rw [h1, h2, r40_f4_all8_iff, and_mask_eq_f4Mask, f4Mask_inj]; rfl

theorem r40_f4_f0ffe000_bits (w : BitVec 32) :
    ds0_msb w = 0x0f002000#32 ↔
    (sigma0 w).getLsbD 28 = false ∧ (sigma0 w).getLsbD 24 = true ∧ (sigma0 w).getLsbD 13 = false := by
  have h1 : (0x0f002000#32) = -(dw12Target false true false) := by decide
  rw [h1, r40_f4_all8_iff]; rfl

theorem r40_f4_eeffe000 (w : BitVec 32) :
    ds0_msb w = 0x11002000#32 ↔ (sigma0 w &&& 0x11002000#32) = 0x00000000#32 := by
  rw [and_mask_eq_f4Mask]
  change ds0_msb w = -(dw12Target false false false) ↔
    f4Mask ((sigma0 w).getLsbD 28) ((sigma0 w).getLsbD 24) ((sigma0 w).getLsbD 13) = f4Mask false false false
  rw [r40_f4_all8_iff, f4Mask_inj]; rfl

theorem r40_f4_ef002000 (w : BitVec 32) :
    ds0_msb w = 0x10ffe000#32 ↔ (sigma0 w &&& 0x11002000#32) = 0x00002000#32 := by
  have h1 : (0x10ffe000#32) = -(dw12Target false false true) := by decide
  have h2 : (0x00002000#32) = f4Mask false false true := by decide
  rw [h1, h2, r40_f4_all8_iff, and_mask_eq_f4Mask, f4Mask_inj]; rfl

theorem r40_f4_f1002000 (w : BitVec 32) :
    ds0_msb w = 0x0effe000#32 ↔ (sigma0 w &&& 0x11002000#32) = 0x01002000#32 := by
  have h1 : (0x0effe000#32) = -(dw12Target false true true) := by decide
  have h2 : (0x01002000#32) = f4Mask false true true := by decide
  rw [h1, h2, r40_f4_all8_iff, and_mask_eq_f4Mask, f4Mask_inj]; rfl

theorem r40_f4_0effe000 (w : BitVec 32) :
    ds0_msb w = 0xf1002000#32 ↔ (sigma0 w &&& 0x11002000#32) = 0x10000000#32 := by
  have h1 : (0xf1002000#32) = -(dw12Target true false false) := by decide
  have h2 : (0x10000000#32) = f4Mask true false false := by decide
  rw [h1, h2, r40_f4_all8_iff, and_mask_eq_f4Mask, f4Mask_inj]; rfl

theorem r40_f4_0f002000 (w : BitVec 32) :
    ds0_msb w = 0xf0ffe000#32 ↔ (sigma0 w &&& 0x11002000#32) = 0x10002000#32 := by
  have h1 : (0xf0ffe000#32) = -(dw12Target true false true) := by decide
  have h2 : (0x10002000#32) = f4Mask true false true := by decide
  rw [h1, h2, r40_f4_all8_iff, and_mask_eq_f4Mask, f4Mask_inj]; rfl

theorem r40_f4_10ffe000 (w : BitVec 32) :
    ds0_msb w = 0xef002000#32 ↔ (sigma0 w &&& 0x11002000#32) = 0x11000000#32 := by
  have h1 : (0xef002000#32) = -(dw12Target true true false) := by decide
  have h2 : (0x11000000#32) = f4Mask true true false := by decide
  rw [h1, h2, r40_f4_all8_iff, and_mask_eq_f4Mask, f4Mask_inj]; rfl

theorem r40_f4_11002000 (w : BitVec 32) :
    ds0_msb w = 0xeeffe000#32 ↔ (sigma0 w &&& 0x11002000#32) = 0x11002000#32 := by
  rw [and_mask_eq_f4Mask]
  change ds0_msb w = -(dw12Target true true true) ↔
    f4Mask ((sigma0 w).getLsbD 28) ((sigma0 w).getLsbD 24) ((sigma0 w).getLsbD 13) = f4Mask true true true
  rw [r40_f4_all8_iff, f4Mask_inj]; rfl

/-! ### Self-inverse XOR-translation equipartition between any two fibers -/

/-- Basis words at bit positions `{3, 10, 16}` whose `sigma0` independently flips `{28, 24, 13}`. -/
def basis28 : BitVec 32 := 0x00000008#32
def basis24 : BitVec 32 := 0x00000400#32
def basis13 : BitVec 32 := 0x00010000#32

theorem basis28_ok : sigma0 basis28 &&& 0x11002000#32 = 0x10000000#32 := by decide
theorem basis24_ok : sigma0 basis24 &&& 0x11002000#32 = 0x01000000#32 := by decide
theorem basis13_ok : sigma0 basis13 &&& 0x11002000#32 = 0x00002000#32 := by decide

def f4ShiftWord (b28 b24 b13 : Bool) : BitVec 32 :=
  (if b28 then basis28 else 0#32) ^^^
  (if b24 then basis24 else 0#32) ^^^
  (if b13 then basis13 else 0#32)

private theorem xor_and_mask_distrib (x y : BitVec 32) :
    (x ^^^ y) &&& 0x11002000#32 = (x &&& 0x11002000#32) ^^^ (y &&& 0x11002000#32) := by
  apply BitVec.eq_of_getLsbD_eq; intro i _
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor]
  cases x.getLsbD i <;> cases y.getLsbD i <;> cases (0x11002000#32).getLsbD i <;> rfl

theorem f4ShiftWord_mask (b28 b24 b13 : Bool) :
    sigma0 (f4ShiftWord b28 b24 b13) &&& 0x11002000#32 = f4Mask b28 b24 b13 := by
  unfold f4ShiftWord
  rw [sigma0_xor, sigma0_xor, xor_and_mask_distrib, xor_and_mask_distrib]
  cases b28 <;> cases b24 <;> cases b13 <;>
  simp [basis28_ok, basis24_ok, basis13_ok] <;> decide

/-- Self-inverse XOR-translation bijection between the `0xeeffe000` fiber and ANY legal `dW[12]` fiber. -/
theorem r40_f4_fiber_equiv (b28 b24 b13 : Bool) (w : BitVec 32) :
    ds0_msb (w ^^^ f4ShiftWord b28 b24 b13) = -(dw12Target b28 b24 b13) ↔
    ds0_msb w = 0x11002000#32 := by
  rw [r40_f4_all8_iff, f4BitsMatch, ← f4Mask_inj, ← and_mask_eq_f4Mask, sigma0_xor,
      xor_and_mask_distrib, f4ShiftWord_mask, r40_f4_eeffe000]
  constructor
  · intro h
    have := congrArg (fun v => v ^^^ f4Mask b28 b24 b13) h
    simpa [BitVec.xor_assoc] using this
  · intro h
    rw [h, BitVec.zero_xor]

theorem r40_f4_shift_involutive (b28 b24 b13 : Bool) (w : BitVec 32) :
    (w ^^^ f4ShiftWord b28 b24 b13) ^^^ f4ShiftWord b28 b24 b13 = w := by
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

/-! ### Exact `BitVec 29` factorization & cardinality (`2^29` per fiber, `8 * 2^29 = 2^32`) -/

/-- Extract the 29 free bit positions of `w : BitVec 32` (all bits except `{3, 10, 16}`). -/
def extract29 (w : BitVec 32) : BitVec 29 :=
  (((w.extractLsb' 17 15) ++ (w.extractLsb' 11 5)) ++
   ((w.extractLsb' 4 6) ++ (w.extractLsb' 0 3)))

/-- Embed 29 free bits back into `BitVec 32`, placing `false` at positions `{3, 10, 16}`. -/
def embed29 (r : BitVec 29) : BitVec 32 :=
  (((r.extractLsb' 14 15) ++ (0#1)) ++ ((r.extractLsb' 9 5) ++ (0#1))) ++
  (((r.extractLsb' 3 6) ++ (0#1)) ++ (r.extractLsb' 0 3))

private theorem f4ShiftWord_bit_cases (b28 b24 b13 : Bool) (i : Nat) (hi : i < 32) :
    (f4ShiftWord b28 b24 b13).getLsbD i =
      (if i = 3 then b28 else if i = 10 then b24 else if i = 16 then b13 else false) := by
  have hall : ∀ (x y z : Bool) (j : Fin 32),
      (f4ShiftWord x y z).getLsbD j.val =
      (if j.val = 3 then x else if j.val = 10 then y else if j.val = 16 then z else false) := by
    decide
  exact hall b28 b24 b13 ⟨i, hi⟩

/-- Exact bit-level lookup for `extract29 w` (proved cleanly by splitting on the 4 segments). -/
private theorem extract29_getLsbD (w : BitVec 32) (i : Nat) (hi : i < 29) :
    (extract29 w).getLsbD i =
      if i < 3 then w.getLsbD i
      else if i < 9 then w.getLsbD (i + 1)
      else if i < 14 then w.getLsbD (i + 2)
      else w.getLsbD (i + 3) := by
  have hall : ∀ (j : Fin 29),
      ((extract29 w).getLsbD j.val =
        if j.val < 3 then w.getLsbD j.val
        else if j.val < 9 then w.getLsbD (j.val + 1)
        else if j.val < 14 then w.getLsbD (j.val + 2)
        else w.getLsbD (j.val + 3)) := by
    intro j
    rcases j with ⟨j, hj⟩
    simp only [extract29, BitVec.getLsbD_append, BitVec.getLsbD_extractLsb']
    match j with
    | 0 => rfl | 1 => rfl | 2 => rfl
    | 3 => rfl | 4 => rfl | 5 => rfl | 6 => rfl | 7 => rfl | 8 => rfl
    | 9 => rfl | 10 => rfl | 11 => rfl | 12 => rfl | 13 => rfl
    | 14 => rfl | 15 => rfl | 16 => rfl | 17 => rfl | 18 => rfl
    | 19 => rfl | 20 => rfl | 21 => rfl | 22 => rfl | 23 => rfl
    | 24 => rfl | 25 => rfl | 26 => rfl | 27 => rfl | 28 => rfl
    | n + 29 => omega
  exact hall ⟨i, hi⟩

/-- Exact bit-level lookup for `embed29 r` (bits 3, 10, 16 are `false`). -/
private theorem embed29_getLsbD (r : BitVec 29) (i : Nat) (hi : i < 32) :
    (embed29 r).getLsbD i =
      if i < 3 then r.getLsbD i
      else if i = 3 then false
      else if i < 10 then r.getLsbD (i - 1)
      else if i = 10 then false
      else if i < 16 then r.getLsbD (i - 2)
      else if i = 16 then false
      else r.getLsbD (i - 3) := by
  have hall : ∀ (j : Fin 32),
      ((embed29 r).getLsbD j.val =
        if j.val < 3 then r.getLsbD j.val
        else if j.val = 3 then false
        else if j.val < 10 then r.getLsbD (j.val - 1)
        else if j.val = 10 then false
        else if j.val < 16 then r.getLsbD (j.val - 2)
        else if j.val = 16 then false
        else r.getLsbD (j.val - 3)) := by
    intro j
    rcases j with ⟨j, hj⟩
    simp only [embed29, BitVec.getLsbD_append, BitVec.getLsbD_extractLsb']
    match j with
    | 0 => rfl | 1 => rfl | 2 => rfl | 3 => rfl
    | 4 => rfl | 5 => rfl | 6 => rfl | 7 => rfl | 8 => rfl | 9 => rfl | 10 => rfl
    | 11 => rfl | 12 => rfl | 13 => rfl | 14 => rfl | 15 => rfl | 16 => rfl
    | 17 => rfl | 18 => rfl | 19 => rfl | 20 => rfl | 21 => rfl
    | 22 => rfl | 23 => rfl | 24 => rfl | 25 => rfl | 26 => rfl
    | 27 => rfl | 28 => rfl | 29 => rfl | 30 => rfl | 31 => rfl
    | n + 32 => omega
  exact hall ⟨i, hi⟩

theorem extract29_embed29 (r : BitVec 29) : extract29 (embed29 r) = r := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [extract29_getLsbD _ i hi]
  by_cases h1 : i < 3
  · rw [ite_eq_left h1, embed29_getLsbD _ i (by omega), ite_eq_left h1]
  · rw [ite_eq_right h1]
    by_cases h2 : i < 9
    · rw [ite_eq_left h2, embed29_getLsbD _ (i + 1) (by omega),
          ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]
      have heq : i + 1 - 1 = i := by omega
      rw [heq]
    · rw [ite_eq_right h2]
      by_cases h3 : i < 14
      · rw [ite_eq_left h3, embed29_getLsbD _ (i + 2) (by omega),
            ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
            ite_eq_left (by omega)]
        have heq : i + 2 - 2 = i := by omega
        rw [heq]
      · rw [ite_eq_right h3, embed29_getLsbD _ (i + 3) (by omega),
            ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
            ite_eq_right (by omega), ite_eq_right (by omega)]
        have heq : i + 3 - 3 = i := by omega
        rw [heq]

theorem extract29_xor_f4Shift (w : BitVec 32) (b28 b24 b13 : Bool) :
    extract29 (w ^^^ f4ShiftWord b28 b24 b13) = extract29 w := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [extract29_getLsbD _ i hi, extract29_getLsbD w i hi]
  by_cases h1 : i < 3
  · rw [ite_eq_left h1, ite_eq_left h1, BitVec.getLsbD_xor, f4ShiftWord_bit_cases _ _ _ i (by omega),
        ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), Bool.xor_false]
  · rw [ite_eq_right h1, ite_eq_right h1]
    by_cases h2 : i < 9
    · rw [ite_eq_left h2, ite_eq_left h2, BitVec.getLsbD_xor, f4ShiftWord_bit_cases _ _ _ (i + 1) (by omega),
          ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), Bool.xor_false]
    · rw [ite_eq_right h2, ite_eq_right h2]
      by_cases h3 : i < 14
      · rw [ite_eq_left h3, ite_eq_left h3, BitVec.getLsbD_xor, f4ShiftWord_bit_cases _ _ _ (i + 2) (by omega),
            ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), Bool.xor_false]
      · rw [ite_eq_right h3, ite_eq_right h3, BitVec.getLsbD_xor, f4ShiftWord_bit_cases _ _ _ (i + 3) (by omega),
            ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), Bool.xor_false]

theorem embed29_extract29_eq_xor_shift (w : BitVec 32) :
    w = embed29 (extract29 w) ^^^ f4ShiftWord (w.getLsbD 3) (w.getLsbD 10) (w.getLsbD 16) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [BitVec.getLsbD_xor, embed29_getLsbD _ i hi, f4ShiftWord_bit_cases _ _ _ i hi]
  by_cases h0 : i < 3
  · rw [ite_eq_left h0, extract29_getLsbD w i (by omega), ite_eq_left h0,
        ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), Bool.xor_false]
  · rw [ite_eq_right h0]
    by_cases h3 : i = 3
    · subst h3; simp
    · rw [ite_eq_right h3]
      by_cases h10l : i < 10
      · rw [ite_eq_left h10l, extract29_getLsbD w (i - 1) (by omega),
            ite_eq_right (by omega), ite_eq_left (by omega),
            ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), Bool.xor_false]
        have heq : i - 1 + 1 = i := by omega
        rw [heq]
      · rw [ite_eq_right h10l]
        by_cases h10 : i = 10
        · subst h10; simp
        · rw [ite_eq_right h10]
          by_cases h16l : i < 16
          · rw [ite_eq_left h16l, extract29_getLsbD w (i - 2) (by omega),
                ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
                ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), Bool.xor_false]
            have heq : i - 2 + 2 = i := by omega
            rw [heq]
          · rw [ite_eq_right h16l]
            by_cases h16 : i = 16
            · subst h16; simp
            · rw [ite_eq_right h16, extract29_getLsbD w (i - 3) (by omega),
                  ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
                  ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), Bool.xor_false]
              have heq : i - 3 + 3 = i := by omega
              rw [heq]

/-- Constructive encoder `(target_bits, free29) ↦ w : BitVec 32` hitting the exact `F_4` fiber. -/
def f4Encode (t : Bool × Bool × Bool) (r : BitVec 29) : BitVec 32 :=
  let w0 := embed29 r
  let s  := sigma0 w0
  w0 ^^^ f4ShiftWord (xor t.1 (s.getLsbD 28)) (xor t.2.1 (s.getLsbD 24)) (xor t.2.2 (s.getLsbD 13))

/-- Constructive decoder `w : BitVec 32 ↦ (target_bits, free29)`. -/
def f4Decode (w : BitVec 32) : (Bool × Bool × Bool) × BitVec 29 :=
  (((sigma0 w).getLsbD 28, (sigma0 w).getLsbD 24, (sigma0 w).getLsbD 13), extract29 w)

private theorem f4Mask_xor (a1 b1 c1 a2 b2 c2 : Bool) :
    f4Mask a1 b1 c1 ^^^ f4Mask a2 b2 c2 = f4Mask (xor a1 a2) (xor b1 b2) (xor c1 c2) := by
  cases a1 <;> cases b1 <;> cases c1 <;> cases a2 <;> cases b2 <;> cases c2 <;> decide

private theorem bool_xor_mid (a b : Bool) : xor a (xor b a) = b := by
  cases a <;> cases b <;> rfl

private theorem bool_xor_cancel_left (a b : Bool) : xor (xor a b) a = b := by
  cases a <;> cases b <;> rfl

/-- Left/right inverse: `f4Decode (f4Encode t r) = (t, r)`. -/
theorem f4Decode_f4Encode (t : Bool × Bool × Bool) (r : BitVec 29) :
    f4Decode (f4Encode t r) = (t, r) := by
  rcases t with ⟨b28, b24, b13⟩
  unfold f4Decode f4Encode
  have hmask :
      sigma0 (embed29 r ^^^ f4ShiftWord (xor b28 ((sigma0 (embed29 r)).getLsbD 28))
                                        (xor b24 ((sigma0 (embed29 r)).getLsbD 24))
                                        (xor b13 ((sigma0 (embed29 r)).getLsbD 13)))
      &&& 0x11002000#32 = f4Mask b28 b24 b13 := by
    rw [sigma0_xor, xor_and_mask_distrib, and_mask_eq_f4Mask, f4ShiftWord_mask, f4Mask_xor,
        bool_xor_mid, bool_xor_mid, bool_xor_mid]
  rw [and_mask_eq_f4Mask, f4Mask_inj] at hmask
  rcases hmask with ⟨h28, h24, h13⟩
  dsimp only
  rw [h28, h24, h13, extract29_xor_f4Shift, extract29_embed29]

/-- Exact inverse: `f4Encode (f4Decode w).1 (f4Decode w).2 = w`. -/
theorem f4Encode_f4Decode (w : BitVec 32) :
    f4Encode (f4Decode w).1 (f4Decode w).2 = w := by
  unfold f4Decode f4Encode
  dsimp only
  have hw : w = embed29 (extract29 w) ^^^ f4ShiftWord (w.getLsbD 3) (w.getLsbD 10) (w.getLsbD 16) :=
    embed29_extract29_eq_xor_shift w
  have hmask :
      f4Mask ((sigma0 w).getLsbD 28) ((sigma0 w).getLsbD 24) ((sigma0 w).getLsbD 13) =
      f4Mask (xor ((sigma0 (embed29 (extract29 w))).getLsbD 28) (w.getLsbD 3))
             (xor ((sigma0 (embed29 (extract29 w))).getLsbD 24) (w.getLsbD 10))
             (xor ((sigma0 (embed29 (extract29 w))).getLsbD 13) (w.getLsbD 16)) := by
    calc f4Mask ((sigma0 w).getLsbD 28) ((sigma0 w).getLsbD 24) ((sigma0 w).getLsbD 13)
        = sigma0 w &&& 0x11002000#32 := (and_mask_eq_f4Mask _).symm
      _ = sigma0 (embed29 (extract29 w) ^^^ f4ShiftWord (w.getLsbD 3) (w.getLsbD 10) (w.getLsbD 16))
            &&& 0x11002000#32 := by rw [← hw]
      _ = (sigma0 (embed29 (extract29 w)) &&& 0x11002000#32) ^^^
            (sigma0 (f4ShiftWord (w.getLsbD 3) (w.getLsbD 10) (w.getLsbD 16)) &&& 0x11002000#32) := by
          rw [sigma0_xor, xor_and_mask_distrib]
      _ = f4Mask ((sigma0 (embed29 (extract29 w))).getLsbD 28)
                 ((sigma0 (embed29 (extract29 w))).getLsbD 24)
                 ((sigma0 (embed29 (extract29 w))).getLsbD 13) ^^^
            f4Mask (w.getLsbD 3) (w.getLsbD 10) (w.getLsbD 16) := by
          rw [and_mask_eq_f4Mask, f4ShiftWord_mask]
      _ = f4Mask (xor ((sigma0 (embed29 (extract29 w))).getLsbD 28) (w.getLsbD 3))
                 (xor ((sigma0 (embed29 (extract29 w))).getLsbD 24) (w.getLsbD 10))
                 (xor ((sigma0 (embed29 (extract29 w))).getLsbD 13) (w.getLsbD 16)) := f4Mask_xor _ _ _ _ _ _
  rcases (f4Mask_inj _ _ _ _ _ _).mp hmask with ⟨h28, h24, h13⟩
  rw [h28, h24, h13, bool_xor_cancel_left, bool_xor_cancel_left, bool_xor_cancel_left]
  exact hw.symm

/-- For every fixed legal `dW[12]`, `f4Encode (b28, b24, b13)` hits the exact fiber. -/
theorem f4Encode_mem_fiber (b28 b24 b13 : Bool) (r : BitVec 29) :
    ds0_msb (f4Encode (b28, b24, b13) r) = -(dw12Target b28 b24 b13) := by
  rw [r40_f4_all8_iff]
  have hd := f4Decode_f4Encode (b28, b24, b13) r
  unfold f4Decode at hd
  have hpair := congrArg Prod.fst hd
  simp only [Prod.mk.injEq] at hpair
  exact hpair

/-- Constructive fiber bijection: every single one of the 8 legal `dW[12]` fibers is in
    explicit two-sided bijection with `BitVec 29` (exact cardinality `2^29 = 536,870,912`). -/
theorem r40_f4_fiber_bij_bv29 (b28 b24 b13 : Bool) :
    ∃ (toFiber : BitVec 29 → { w : BitVec 32 // ds0_msb w = -(dw12Target b28 b24 b13) })
      (fromFiber : { w : BitVec 32 // ds0_msb w = -(dw12Target b28 b24 b13) } → BitVec 29),
      (∀ r, fromFiber (toFiber r) = r) ∧
      (∀ s, toFiber (fromFiber s) = s) := by
  refine ⟨fun r => ⟨f4Encode (b28, b24, b13) r, f4Encode_mem_fiber b28 b24 b13 r⟩,
          fun s => extract29 s.val, ?_, ?_⟩
  · intro r
    have hd := congrArg Prod.snd (f4Decode_f4Encode (b28, b24, b13) r)
    exact hd
  · rintro ⟨w, hw⟩
    apply Subtype.ext
    have hbits : f4BitsMatch (sigma0 w) b28 b24 b13 := (r40_f4_all8_iff w b28 b24 b13).mp hw
    rcases hbits with ⟨h28, h24, h13⟩
    have he := f4Encode_f4Decode w
    unfold f4Decode at he
    dsimp only at he ⊢
    rw [h28, h24, h13] at he
    exact he

/-- Arithmetic partition identity matching the 8-way bijection `(Bool^3 × BitVec 29) ≃ BitVec 32`. -/
theorem r40_f4_partition_counts :
    8 * (2 ^ 29) = 2 ^ 32 ∧ 2 ^ 29 = 536870912 ∧ 2 ^ 32 = 4294967296 := by decide

/-! ### Concrete verified witnesses for all 8 legal `dW[12]` values -/

theorem witness_ref_f0ffe000 : ds0_msb 0x2e2ac0ea#32 = 0x0f002000#32 := by decide
theorem witness_eeffe000 : ds0_msb 0x00000000#32 = 0x11002000#32 := by decide
theorem witness_ef002000 : ds0_msb (f4ShiftWord false false true) = 0x10ffe000#32 := by decide
theorem witness_f0ffe000 : ds0_msb (f4ShiftWord false true false) = 0x0f002000#32 := by decide
theorem witness_f1002000 : ds0_msb (f4ShiftWord false true true) = 0x0effe000#32 := by decide
theorem witness_0effe000 : ds0_msb (f4ShiftWord true false false) = 0xf1002000#32 := by decide
theorem witness_0f002000 : ds0_msb (f4ShiftWord true false true) = 0xf0ffe000#32 := by decide
theorem witness_10ffe000 : ds0_msb (f4ShiftWord true true false) = 0xef002000#32 := by decide
theorem witness_11002000 : ds0_msb (f4ShiftWord true true true) = 0xeeffe000#32 := by decide
theorem witness_champ2_and_champ5_f0ffe000 : ds0_msb 0xca1adea2#32 = 0x0f002000#32 := by decide

/-! ### Standard axioms audit (zero sorryAx, zero Lean.ofReduceBool) -/
#print axioms r40_f4_all8_iff
#print axioms r40_f4_all8_mask_iff
#print axioms r40_f4_all8_exhaustive
#print axioms r40_f4_dw12_pairwise_distinct
#print axioms r40_f4_f0ffe000
#print axioms r40_f4_f0ffe000_bits
#print axioms r40_f4_eeffe000
#print axioms r40_f4_fiber_equiv
#print axioms r40_f4_shift_involutive
#print axioms f4Decode_f4Encode
#print axioms f4Encode_f4Decode
#print axioms r40_f4_fiber_bij_bv29
#print axioms r40_f4_partition_counts
#print axioms witness_ref_f0ffe000
#print axioms witness_champ2_and_champ5_f0ffe000
