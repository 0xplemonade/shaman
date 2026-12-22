/-!
Zero-import Lean 4.35.0 formalization of:
1. Single-round SHA-256 `BitVec 32` word inversion bijection (`sha256_round_w_invert_iff`,
   `sha256_round_w_left_inv`, `sha256_round_w_right_inv`).
2. End-to-end 8-round `S_8`-steering bijection (`run8` vs `steer8`): for every fixed
   prior chaining state `CV_1 = (A[-4..-1], E[-4..-1])`, target 8-round anchor state
   `S_8 = (A[4..7], E[4..7])`, and round constants `K[0..7]`, `steer8` is the exact
   two-sided inverse of `run8` (`s8_steering_right_inv`, `s8_steering_left_inv`,
   `s8_steering_iff`).
3. Non-trivial SHA-256 message-schedule differential identities used in the R=40 online
   schedule: `t=27` fiber cancellation (`r40_t27_sched_cancel_iff`), `t=18` `W[16]/dW[11]`
   cancellation (`r40_t18_w16_d11_cancel_iff`), `t=21` `F_6` condition (`r40_t21_f6_iff`),
   combined `W[16]` realignment (`r40_w16_realignment`), and a concrete `champ2` fiber-0
   verification (`r40_t27_champ2_fiber0_ok`).
4. Sanity check of `sha256_step` against round 0 of FIPS-180-4 SHA-256 on `IV_0`
   (`sha256_step_fips_round0_check`) and instantiation of `s8_steering_left_inv` on `IV_0`
   (`run8_fips_zero_block_check`).

Scope note: This file proves the algebraic 8-round bijection and message-schedule
identities over `BitVec 32`. It does not prove statistical independence across Block-0
nonces or C-to-Lean compilation refinement.
-/

def rotr32 (x : BitVec 32) (n : Nat) : BitVec 32 :=
  (x >>> n) ||| (x <<< (32 - n))

def S0 (x : BitVec 32) : BitVec 32 :=
  rotr32 x 2 ^^^ rotr32 x 13 ^^^ rotr32 x 22

def S1 (x : BitVec 32) : BitVec 32 :=
  rotr32 x 6 ^^^ rotr32 x 11 ^^^ rotr32 x 25

def sigma0 (x : BitVec 32) : BitVec 32 :=
  rotr32 x 7 ^^^ rotr32 x 18 ^^^ (x >>> 3)

def sigma1 (x : BitVec 32) : BitVec 32 :=
  rotr32 x 17 ^^^ rotr32 x 19 ^^^ (x >>> 10)

def Ch (x y z : BitVec 32) : BitVec 32 :=
  (x &&& y) ^^^ ((~~~x) &&& z)

def Maj (x y z : BitVec 32) : BitVec 32 :=
  (x &&& y) ^^^ (x &&& z) ^^^ (y &&& z)

def ds0 (w dw : BitVec 32) : BitVec 32 :=
  sigma0 (w + dw) - sigma0 w

def ds1 (w dw : BitVec 32) : BitVec 32 :=
  sigma1 (w + dw) - sigma1 w

/-- Single SHA-256 round `T1` value. -/
def sha256_T1 (e f g h k w : BitVec 32) : BitVec 32 :=
  h + S1 e + Ch e f g + k + w

/-- Single SHA-256 round `T2` value. -/
def sha256_T2 (a b c : BitVec 32) : BitVec 32 :=
  S0 a + Maj a b c

/-- Single SHA-256 round outputs `(a_next, e_next)`. -/
def sha256_round_ae (a b c d e f g h k w : BitVec 32) : BitVec 32 × BitVec 32 :=
  let t1 := sha256_T1 e f g h k w
  let t2 := sha256_T2 a b c
  (t1 + t2, d + t1)

/-- Algebraic inverse solving `W_t` from `(d, e, f, g, h, k, e_next)`. -/
def sha256_invert_w (d e f g h k e_next : BitVec 32) : BitVec 32 :=
  (e_next - d) - (h + S1 e + Ch e f g + k)

/-- Exact single-round algebraic characterization of `W_t` recovery. -/
theorem sha256_round_w_invert_iff (a b c d e f g h k w a_next e_next : BitVec 32) :
    sha256_round_ae a b c d e f g h k w = (a_next, e_next) ↔
    (w = sha256_invert_w d e f g h k e_next ∧
     a_next = (e_next - d) + sha256_T2 a b c) := by
  constructor
  · intro hpair
    simp only [sha256_round_ae, Prod.mk.injEq] at hpair
    rcases hpair with ⟨ha, he⟩
    have ht1 : e_next - d = sha256_T1 e f g h k w := by
      rw [← he, BitVec.add_comm d _, BitVec.add_sub_cancel]
    refine ⟨?_, ?_⟩
    · simp only [sha256_invert_w, ht1, sha256_T1]
      rw [BitVec.add_comm (h + S1 e + Ch e f g + k) w, BitVec.add_sub_cancel]
    · rw [ht1, ha]
  · rintro ⟨hw, ha⟩
    simp only [sha256_round_ae, Prod.mk.injEq]
    have ht1 : sha256_T1 e f g h k w = e_next - d := by
      rw [hw]
      simp only [sha256_T1, sha256_invert_w]
      rw [BitVec.add_comm (h + S1 e + Ch e f g + k) _, BitVec.sub_add_cancel]
    constructor
    · rw [ht1, ha]
    · rw [ht1, BitVec.add_comm d _, BitVec.sub_add_cancel]

/-- Left inverse of single-round `W_t` recovery. -/
theorem sha256_round_w_left_inv (a b c d e f g h k w : BitVec 32) :
    sha256_invert_w d e f g h k (sha256_round_ae a b c d e f g h k w).2 = w := by
  simp only [sha256_round_ae, sha256_invert_w, sha256_T1]
  rw [BitVec.add_comm d _, BitVec.add_sub_cancel,
      BitVec.add_comm (h + S1 e + Ch e f g + k) w, BitVec.add_sub_cancel]

/-- Right inverse of single-round `W_t` recovery on the round fiber. -/
theorem sha256_round_w_right_inv (a b c d e f g h k a_next e_next : BitVec 32)
    (ha : a_next = (e_next - d) + sha256_T2 a b c) :
    sha256_round_ae a b c d e f g h k (sha256_invert_w d e f g h k e_next) = (a_next, e_next) :=
  (sha256_round_w_invert_iff a b c d e f g h k _ a_next e_next).mpr ⟨rfl, ha⟩

/-! ### Full 8-round `S_8`-steering bijection over `BitVec 32` -/

/-- 8-word SHA-256 working state `(a0,a1,a2,a3) = (d,c,b,a)` and `(e0,e1,e2,e3) = (h,g,f,e)`. -/
@[ext]
structure State8 where
  a0 : BitVec 32
  a1 : BitVec 32
  a2 : BitVec 32
  a3 : BitVec 32
  e0 : BitVec 32
  e1 : BitVec 32
  e2 : BitVec 32
  e3 : BitVec 32
  deriving DecidableEq, Repr

/-- Eight message words (or round constants) `0..7`. -/
@[ext]
structure Words8 where
  w0 : BitVec 32
  w1 : BitVec 32
  w2 : BitVec 32
  w3 : BitVec 32
  w4 : BitVec 32
  w5 : BitVec 32
  w6 : BitVec 32
  w7 : BitVec 32
  deriving DecidableEq, Repr

/-- One exact FIPS-180-4 SHA-256 compression round on `State8`. -/
def sha256_step (s : State8) (k w : BitVec 32) : State8 :=
  let t1 := sha256_T1 s.e3 s.e2 s.e1 s.e0 k w
  let t2 := sha256_T2 s.a3 s.a2 s.a1
  { a0 := s.a1, a1 := s.a2, a2 := s.a3, a3 := t1 + t2,
    e0 := s.e1, e1 := s.e2, e2 := s.e3, e3 := s.a0 + t1 }

/-- Forward execution of rounds `0..7` from `cv1` using constants `ks` and words `ws`. -/
def run8 (cv1 : State8) (ks ws : Words8) : State8 :=
  let s1 := sha256_step cv1 ks.w0 ws.w0
  let s2 := sha256_step s1  ks.w1 ws.w1
  let s3 := sha256_step s2  ks.w2 ws.w2
  let s4 := sha256_step s3  ks.w3 ws.w3
  let s5 := sha256_step s4  ks.w4 ws.w4
  let s6 := sha256_step s5  ks.w5 ws.w5
  let s7 := sha256_step s6  ks.w6 ws.w6
  sha256_step s7 ks.w7 ws.w7

/-- Exact 3-phase `S_8`-steering map `(cv1, s8, ks) ↦ W[0..7]` matching `steer_s8_to_w07`:
    Phase 1: recover `A[3..0]` backwards from rounds `7, 6, 5, 4`.
    Phase 2: recover `E[0..3]` forwards from rounds `0, 1, 2, 3`.
    Phase 3: invert `W[0..7]` using `sha256_invert_w`. -/
def steer8 (cv1 s8 : State8) (ks : Words8) : Words8 :=
  let am4 := cv1.a0; let am3 := cv1.a1; let am2 := cv1.a2; let am1 := cv1.a3
  let em4 := cv1.e0; let em3 := cv1.e1; let em2 := cv1.e2; let em1 := cv1.e3
  let a4  := s8.a0;  let a5  := s8.a1;  let a6  := s8.a2;  let a7  := s8.a3
  let e4  := s8.e0;  let e5  := s8.e1;  let e6  := s8.e2;  let e7  := s8.e3
  let a3 := e7 - a7 + sha256_T2 a6 a5 a4
  let a2 := e6 - a6 + sha256_T2 a5 a4 a3
  let a1 := e5 - a5 + sha256_T2 a4 a3 a2
  let a0 := e4 - a4 + sha256_T2 a3 a2 a1
  let e0 := a0 - sha256_T2 am1 am2 am3 + am4
  let e1 := a1 - sha256_T2 a0  am1 am2 + am3
  let e2 := a2 - sha256_T2 a1  a0  am1 + am2
  let e3 := a3 - sha256_T2 a2  a1  a0  + am1
  { w0 := sha256_invert_w am4 em1 em2 em3 em4 ks.w0 e0,
    w1 := sha256_invert_w am3 e0  em1 em2 em3 ks.w1 e1,
    w2 := sha256_invert_w am2 e1  e0  em1 em2 ks.w2 e2,
    w3 := sha256_invert_w am1 e2  e1  e0  em1 ks.w3 e3,
    w4 := sha256_invert_w a0  e3  e2  e1  e0  ks.w4 e4,
    w5 := sha256_invert_w a1  e4  e3  e2  e1  ks.w5 e5,
    w6 := sha256_invert_w a2  e5  e4  e3  e2  ks.w6 e6,
    w7 := sha256_invert_w a3  e6  e5  e4  e3  ks.w7 e7 }

private theorem bv32_neg_add_self (x : BitVec 32) : -x + x = 0#32 := by
  rw [BitVec.add_comm, ← BitVec.sub_eq_add_neg, BitVec.sub_self]

/-- O(1) single-step forward inversion lemma (prevents term blowup across 8 rounds). -/
private theorem step_fwd_inv (s : State8) (k a_next e_next : BitVec 32)
    (hrel : e_next = a_next - sha256_T2 s.a3 s.a2 s.a1 + s.a0) :
    sha256_step s k (sha256_invert_w s.a0 s.e3 s.e2 s.e1 s.e0 k e_next) =
    { a0 := s.a1, a1 := s.a2, a2 := s.a3, a3 := a_next,
      e0 := s.e1, e1 := s.e2, e2 := s.e3, e3 := e_next } := by
  have ht1 : sha256_T1 s.e3 s.e2 s.e1 s.e0 k
      (sha256_invert_w s.a0 s.e3 s.e2 s.e1 s.e0 k e_next) = e_next - s.a0 := by
    unfold sha256_T1 sha256_invert_w
    rw [BitVec.add_comm (s.e0 + S1 s.e3 + Ch s.e3 s.e2 s.e1 + k) _, BitVec.sub_add_cancel]
  have ha : (e_next - s.a0) + sha256_T2 s.a3 s.a2 s.a1 = a_next := by
    rw [hrel, BitVec.add_sub_cancel, BitVec.sub_add_cancel]
  have he : s.a0 + (e_next - s.a0) = e_next := by
    rw [BitVec.add_comm, BitVec.sub_add_cancel]
  unfold sha256_step
  dsimp only
  rw [ht1, ha, he]

/-- Relation `a_old = e_new - a_new + T2` implies `e_new = a_new - T2 + a_old`. -/
private theorem rel_from_back (e_new a_new t2 : BitVec 32) :
    e_new = a_new - t2 + (e_new - a_new + t2) := by
  have h : (a_new - t2) + (e_new - a_new + t2) = e_new := by
    rw [BitVec.add_comm (e_new - a_new) t2, ← BitVec.add_assoc (a_new - t2) t2 (e_new - a_new),
        BitVec.sub_add_cancel, BitVec.add_comm a_new (e_new - a_new), BitVec.sub_add_cancel]
  exact h.symm

private theorem right_inv_core (cv1 s8 : State8) (ks : Words8)
    (a3 a2 a1 a0 e0 e1 e2 e3 : BitVec 32)
    (ha3 : a3 = s8.e3 - s8.a3 + sha256_T2 s8.a2 s8.a1 s8.a0)
    (ha2 : a2 = s8.e2 - s8.a2 + sha256_T2 s8.a1 s8.a0 a3)
    (ha1 : a1 = s8.e1 - s8.a1 + sha256_T2 s8.a0 a3 a2)
    (ha0 : a0 = s8.e0 - s8.a0 + sha256_T2 a3 a2 a1)
    (he0 : e0 = a0 - sha256_T2 cv1.a3 cv1.a2 cv1.a1 + cv1.a0)
    (he1 : e1 = a1 - sha256_T2 a0 cv1.a3 cv1.a2 + cv1.a1)
    (he2 : e2 = a2 - sha256_T2 a1 a0 cv1.a3 + cv1.a2)
    (he3 : e3 = a3 - sha256_T2 a2 a1 a0 + cv1.a3) :
    let ws : Words8 :=
      { w0 := sha256_invert_w cv1.a0 cv1.e3 cv1.e2 cv1.e1 cv1.e0 ks.w0 e0,
        w1 := sha256_invert_w cv1.a1 e0     cv1.e3 cv1.e2 cv1.e1 ks.w1 e1,
        w2 := sha256_invert_w cv1.a2 e1     e0     cv1.e3 cv1.e2 ks.w2 e2,
        w3 := sha256_invert_w cv1.a3 e2     e1     e0     cv1.e3 ks.w3 e3,
        w4 := sha256_invert_w a0     e3     e2     e1     e0     ks.w4 s8.e0,
        w5 := sha256_invert_w a1     s8.e0  e3     e2     e1     ks.w5 s8.e1,
        w6 := sha256_invert_w a2     s8.e1  s8.e0  e3     e2     ks.w6 s8.e2,
        w7 := sha256_invert_w a3     s8.e2  s8.e1  s8.e0  e3     ks.w7 s8.e3 }
    run8 cv1 ks ws = s8 := by
  have hs1 := step_fwd_inv cv1 ks.w0 a0 e0 he0
  have hs2 := step_fwd_inv ⟨cv1.a1, cv1.a2, cv1.a3, a0, cv1.e1, cv1.e2, cv1.e3, e0⟩ ks.w1 a1 e1 he1
  have hs3 := step_fwd_inv ⟨cv1.a2, cv1.a3, a0, a1, cv1.e2, cv1.e3, e0, e1⟩ ks.w2 a2 e2 he2
  have hs4 := step_fwd_inv ⟨cv1.a3, a0, a1, a2, cv1.e3, e0, e1, e2⟩ ks.w3 a3 e3 he3
  have hs5 := step_fwd_inv ⟨a0, a1, a2, a3, e0, e1, e2, e3⟩ ks.w4 s8.a0 s8.e0
    (by rw [ha0]; exact rel_from_back _ _ _)
  have hs6 := step_fwd_inv ⟨a1, a2, a3, s8.a0, e1, e2, e3, s8.e0⟩ ks.w5 s8.a1 s8.e1
    (by rw [ha1]; exact rel_from_back _ _ _)
  have hs7 := step_fwd_inv ⟨a2, a3, s8.a0, s8.a1, e2, e3, s8.e0, s8.e1⟩ ks.w6 s8.a2 s8.e2
    (by rw [ha2]; exact rel_from_back _ _ _)
  have hs8 := step_fwd_inv ⟨a3, s8.a0, s8.a1, s8.a2, e3, s8.e0, s8.e1, s8.e2⟩ ks.w7 s8.a3 s8.e3
    (by rw [ha3]; exact rel_from_back _ _ _)
  dsimp only [run8]
  rw [hs1, hs2, hs3, hs4, hs5, hs6, hs7, hs8]

/-- Right inverse of the full 8-round `S_8`-steering map (O(8) linear proof). -/
theorem s8_steering_right_inv (cv1 s8 : State8) (ks : Words8) :
    run8 cv1 ks (steer8 cv1 s8 ks) = s8 :=
  right_inv_core cv1 s8 ks _ _ _ _ _ _ _ _ rfl rfl rfl rfl rfl rfl rfl rfl

/-- O(1) backward recovery of `s.a0` from `sha256_step s k w`. -/
private theorem step_back_a0 (s : State8) (k w : BitVec 32) :
    (sha256_step s k w).e3 - (sha256_step s k w).a3 + sha256_T2 s.a3 s.a2 s.a1 = s.a0 := by
  unfold sha256_step
  dsimp only
  have h : ∀ (d t1 t2 : BitVec 32), (d + t1) - (t1 + t2) + t2 = d := by
    intro d t1 t2
    rw [BitVec.sub_eq_add_neg (d + t1), BitVec.neg_add, BitVec.sub_eq_add_neg (-t1),
        BitVec.add_assoc d t1 (-t1 + -t2), ← BitVec.add_assoc t1 (-t1) (-t2),
        BitVec.add_comm t1 (-t1), bv32_neg_add_self, BitVec.zero_add,
        ← BitVec.sub_eq_add_neg, BitVec.sub_add_cancel]
  exact h s.a0 _ _

/-- O(1) forward recovery of `e_next` from `sha256_step s k w`. -/
private theorem step_fwd_e3 (s : State8) (k w : BitVec 32) :
    (sha256_step s k w).a3 - sha256_T2 s.a3 s.a2 s.a1 + s.a0 = (sha256_step s k w).e3 := by
  unfold sha256_step
  dsimp only
  rw [BitVec.add_sub_cancel, BitVec.add_comm]

/-- O(1) recovery of `w` from `sha256_step s k w`. -/
private theorem step_inv_w (s : State8) (k w : BitVec 32) :
    sha256_invert_w s.a0 s.e3 s.e2 s.e1 s.e0 k (sha256_step s k w).e3 = w := by
  unfold sha256_step sha256_invert_w sha256_T1
  dsimp only
  rw [BitVec.add_comm s.a0 _, BitVec.add_sub_cancel,
      BitVec.add_comm (s.e0 + S1 s.e3 + Ch s.e3 s.e2 s.e1 + k) w, BitVec.add_sub_cancel]

private theorem left_inv_core (cv1 s1 s2 s3 s4 s5 s6 s7 s8 : State8) (ks ws : Words8)
    (h1 : s1 = sha256_step cv1 ks.w0 ws.w0)
    (h2 : s2 = sha256_step s1  ks.w1 ws.w1)
    (h3 : s3 = sha256_step s2  ks.w2 ws.w2)
    (h4 : s4 = sha256_step s3  ks.w3 ws.w3)
    (h5 : s5 = sha256_step s4  ks.w4 ws.w4)
    (h6 : s6 = sha256_step s5  ks.w5 ws.w5)
    (h7 : s7 = sha256_step s6  ks.w6 ws.w6)
    (h8 : s8 = sha256_step s7  ks.w7 ws.w7) :
    steer8 cv1 s8 ks = ws := by
  have h1a0 : s1.a0 = cv1.a1 := by rw [h1]; rfl
  have h1a1 : s1.a1 = cv1.a2 := by rw [h1]; rfl
  have h1a2 : s1.a2 = cv1.a3 := by rw [h1]; rfl
  have h1e0 : s1.e0 = cv1.e1 := by rw [h1]; rfl
  have h1e1 : s1.e1 = cv1.e2 := by rw [h1]; rfl
  have h1e2 : s1.e2 = cv1.e3 := by rw [h1]; rfl
  have h2a0 : s2.a0 = cv1.a2 := by rw [h2]; exact h1a1
  have h2a1 : s2.a1 = cv1.a3 := by rw [h2]; exact h1a2
  have h2a2 : s2.a2 = s1.a3  := by rw [h2]; rfl
  have h2e0 : s2.e0 = cv1.e2 := by rw [h2]; exact h1e1
  have h2e1 : s2.e1 = cv1.e3 := by rw [h2]; exact h1e2
  have h2e2 : s2.e2 = s1.e3  := by rw [h2]; rfl
  have h3a0 : s3.a0 = cv1.a3 := by rw [h3]; exact h2a1
  have h3a1 : s3.a1 = s1.a3  := by rw [h3]; exact h2a2
  have h3a2 : s3.a2 = s2.a3  := by rw [h3]; rfl
  have h3e0 : s3.e0 = cv1.e3 := by rw [h3]; exact h2e1
  have h3e1 : s3.e1 = s1.e3  := by rw [h3]; exact h2e2
  have h3e2 : s3.e2 = s2.e3  := by rw [h3]; rfl
  have h4a0 : s4.a0 = s1.a3  := by rw [h4]; exact h3a1
  have h4a1 : s4.a1 = s2.a3  := by rw [h4]; exact h3a2
  have h4a2 : s4.a2 = s3.a3  := by rw [h4]; rfl
  have h4e0 : s4.e0 = s1.e3  := by rw [h4]; exact h3e1
  have h4e1 : s4.e1 = s2.e3  := by rw [h4]; exact h3e2
  have h4e2 : s4.e2 = s3.e3  := by rw [h4]; rfl
  have h5a0 : s5.a0 = s2.a3  := by rw [h5]; exact h4a1
  have h5a1 : s5.a1 = s3.a3  := by rw [h5]; exact h4a2
  have h5a2 : s5.a2 = s4.a3  := by rw [h5]; rfl
  have h5e0 : s5.e0 = s2.e3  := by rw [h5]; exact h4e1
  have h5e1 : s5.e1 = s3.e3  := by rw [h5]; exact h4e2
  have h5e2 : s5.e2 = s4.e3  := by rw [h5]; rfl
  have h6a0 : s6.a0 = s3.a3  := by rw [h6]; exact h5a1
  have h6a1 : s6.a1 = s4.a3  := by rw [h6]; exact h5a2
  have h6a2 : s6.a2 = s5.a3  := by rw [h6]; rfl
  have h6e0 : s6.e0 = s3.e3  := by rw [h6]; exact h5e1
  have h6e1 : s6.e1 = s4.e3  := by rw [h6]; exact h5e2
  have h6e2 : s6.e2 = s5.e3  := by rw [h6]; rfl
  have h7a0 : s7.a0 = s4.a3  := by rw [h7]; exact h6a1
  have h7a1 : s7.a1 = s5.a3  := by rw [h7]; exact h6a2
  have h7a2 : s7.a2 = s6.a3  := by rw [h7]; rfl
  have h7e0 : s7.e0 = s4.e3  := by rw [h7]; exact h6e1
  have h7e1 : s7.e1 = s5.e3  := by rw [h7]; exact h6e2
  have h7e2 : s7.e2 = s6.e3  := by rw [h7]; rfl
  have h8a0 : s8.a0 = s5.a3  := by rw [h8]; exact h7a1
  have h8a1 : s8.a1 = s6.a3  := by rw [h8]; exact h7a2
  have h8a2 : s8.a2 = s7.a3  := by rw [h8]; rfl
  have h8e0 : s8.e0 = s5.e3  := by rw [h8]; exact h7e1
  have h8e1 : s8.e1 = s6.e3  := by rw [h8]; exact h7e2
  have h8e2 : s8.e2 = s7.e3  := by rw [h8]; rfl
  have ha3 : s8.e3 - s8.a3 + sha256_T2 s7.a3 s6.a3 s5.a3 = s4.a3 := by
    have t := step_back_a0 s7 ks.w7 ws.w7
    rw [← h8, h7a0, h7a1, h7a2] at t; exact t
  have ha2 : s7.e3 - s7.a3 + sha256_T2 s6.a3 s5.a3 s4.a3 = s3.a3 := by
    have t := step_back_a0 s6 ks.w6 ws.w6
    rw [← h7, h6a0, h6a1, h6a2] at t; exact t
  have ha1 : s6.e3 - s6.a3 + sha256_T2 s5.a3 s4.a3 s3.a3 = s2.a3 := by
    have t := step_back_a0 s5 ks.w5 ws.w5
    rw [← h6, h5a0, h5a1, h5a2] at t; exact t
  have ha0 : s5.e3 - s5.a3 + sha256_T2 s4.a3 s3.a3 s2.a3 = s1.a3 := by
    have t := step_back_a0 s4 ks.w4 ws.w4
    rw [← h5, h4a0, h4a1, h4a2] at t; exact t
  have he0 : s1.a3 - sha256_T2 cv1.a3 cv1.a2 cv1.a1 + cv1.a0 = s1.e3 := by
    have t := step_fwd_e3 cv1 ks.w0 ws.w0; rw [← h1] at t; exact t
  have he1 : s2.a3 - sha256_T2 s1.a3 cv1.a3 cv1.a2 + cv1.a1 = s2.e3 := by
    have t := step_fwd_e3 s1 ks.w1 ws.w1; rw [← h2, h1a0, h1a1, h1a2] at t; exact t
  have he2 : s3.a3 - sha256_T2 s2.a3 s1.a3 cv1.a3 + cv1.a2 = s3.e3 := by
    have t := step_fwd_e3 s2 ks.w2 ws.w2; rw [← h3, h2a0, h2a1, h2a2] at t; exact t
  have he3 : s4.a3 - sha256_T2 s3.a3 s2.a3 s1.a3 + cv1.a3 = s4.e3 := by
    have t := step_fwd_e3 s3 ks.w3 ws.w3; rw [← h4, h3a0, h3a1, h3a2] at t; exact t
  unfold steer8
  dsimp only
  rw [h8a0, h8a1, h8a2, h8e0, h8e1, h8e2, ha3, ha2, ha1, ha0, he0, he1, he2, he3]
  apply Words8.ext
  · have t := step_inv_w cv1 ks.w0 ws.w0; rw [← h1] at t; exact t
  · have t := step_inv_w s1 ks.w1 ws.w1; rw [← h2, h1a0, h1e0, h1e1, h1e2] at t; exact t
  · have t := step_inv_w s2 ks.w2 ws.w2; rw [← h3, h2a0, h2e0, h2e1, h2e2] at t; exact t
  · have t := step_inv_w s3 ks.w3 ws.w3; rw [← h4, h3a0, h3e0, h3e1, h3e2] at t; exact t
  · have t := step_inv_w s4 ks.w4 ws.w4; rw [← h5, h4a0, h4e0, h4e1, h4e2] at t; exact t
  · have t := step_inv_w s5 ks.w5 ws.w5; rw [← h6, h5a0, h5e0, h5e1, h5e2] at t; exact t
  · have t := step_inv_w s6 ks.w6 ws.w6; rw [← h7, h6a0, h6e0, h6e1, h6e2] at t; exact t
  · have t := step_inv_w s7 ks.w7 ws.w7; rw [← h8, h7a0, h7e0, h7e1, h7e2] at t; exact t

/-- Left inverse of the full 8-round `S_8`-steering map (O(8) linear proof). -/
theorem s8_steering_left_inv (cv1 : State8) (ks ws : Words8) :
    steer8 cv1 (run8 cv1 ks ws) ks = ws :=
  left_inv_core cv1 _ _ _ _ _ _ _ _ ks ws rfl rfl rfl rfl rfl rfl rfl rfl

/-- Bijection equivalence: `run8 cv1 ks ws = s8 ↔ ws = steer8 cv1 s8 ks`. -/
theorem s8_steering_iff (cv1 s8 : State8) (ks ws : Words8) :
    run8 cv1 ks ws = s8 ↔ ws = steer8 cv1 s8 ks := by
  constructor
  · intro h; rw [← h, s8_steering_left_inv]
  · intro h; rw [h, s8_steering_right_inv]

/-! ### Non-trivial message-schedule differential identities -/

/-- Exact SHA-256 message-schedule expansion word `W[t]` from `(W[t-2], W[t-7], W[t-15], W[t-16])`. -/
def msgSchedWord (wm2 wm7 wm15 wm16 : BitVec 32) : BitVec 32 :=
  sigma1 wm2 + wm7 + sigma0 wm15 + wm16

private theorem bv32_add_left_comm (a b c : BitVec 32) : a + (b + c) = b + (a + c) := by
  rw [← BitVec.add_assoc, BitVec.add_comm a b, BitVec.add_assoc]

private theorem bv32_add_eq_iff_sub_zero (a b : BitVec 32) :
    a = b ↔ a - b = 0#32 := by
  constructor
  · intro h; rw [h, BitVec.sub_self]
  · intro h
    have h1 := congrArg (fun v => v + b) h
    rw [BitVec.sub_add_cancel, BitVec.zero_add] at h1
    exact h1

/-- `t = 27` schedule cancellation:
    `W'[27] = W[27] ↔ ds1(W[25]; -dk) + d11 + ds0(W[12]; d12) = 0#32`. -/
theorem r40_t27_sched_cancel_iff (w25 w20 w12 w11 dk d11 d12 : BitVec 32) :
    msgSchedWord (w25 + (-dk)) w20 (w12 + d12) (w11 + d11) =
    msgSchedWord w25 w20 w12 w11 ↔
    ds1 w25 (-dk) + d11 + ds0 w12 d12 = 0#32 := by
  rw [bv32_add_eq_iff_sub_zero]
  have hdiff :
      msgSchedWord (w25 + (-dk)) w20 (w12 + d12) (w11 + d11) -
      msgSchedWord w25 w20 w12 w11 =
      ds1 w25 (-dk) + d11 + ds0 w12 d12 := by
    simp only [msgSchedWord, ds1, ds0]
    have hsub : ∀ (x y : BitVec 32), (x + y) - x = y := fun x y => by
      rw [BitVec.add_comm, BitVec.add_sub_cancel]
    have h : ∀ (s1' s1 w20 s0' s0 w11 d11 : BitVec 32),
        ((s1' + w20 + s0' + (w11 + d11)) - (s1 + w20 + s0 + w11)) =
        (s1' - s1) + d11 + (s0' - s0) := by
      intro s1' s1 w20 s0' s0 w11 d11
      have hlhs : s1' + w20 + s0' + (w11 + d11) =
          (s1 + w20 + s0 + w11) + ((s1' - s1) + d11 + (s0' - s0)) := by
        symm
        calc (s1 + w20 + s0 + w11) + ((s1' - s1) + d11 + (s0' - s0))
            = (s1 + (s1' - s1)) + w20 + (s0 + (s0' - s0)) + (w11 + d11) := by
              simp only [BitVec.add_assoc, BitVec.add_comm, bv32_add_left_comm]
          _ = s1' + w20 + s0' + (w11 + d11) := by
              rw [BitVec.add_comm s1 (s1' - s1), BitVec.sub_add_cancel,
                  BitVec.add_comm s0 (s0' - s0), BitVec.sub_add_cancel]
      rw [hlhs, hsub]
    exact h _ _ _ _ _ _ _
  rw [hdiff]

/-- Fiber-equation rearrangement of `t = 27`. -/
theorem r40_t27_fiber_cancel_iff (w25 dk d11 w12 d12 : BitVec 32) :
    ds1 w25 (-dk) + d11 + ds0 w12 d12 = 0#32 ↔
    ds1 w25 (-dk) = -(d11 + ds0 w12 d12) := by
  rw [BitVec.add_assoc]
  constructor
  · intro h
    have h1 := congrArg (fun v => v - (d11 + ds0 w12 d12)) h
    rw [BitVec.add_sub_cancel, BitVec.zero_sub] at h1
    exact h1
  · intro h
    rw [h, bv32_neg_add_self]

/-- `t = 18` schedule cancellation when `W'[16] = W[16] + dk`, `W'[11] = W[11] + d11`. -/
theorem r40_t18_w16_d11_cancel_iff (w16 w11 w3 w2 dk d11 : BitVec 32) :
    msgSchedWord (w16 + dk) (w11 + d11) w3 w2 =
    msgSchedWord w16 w11 w3 w2 ↔
    d11 + ds1 w16 dk = 0#32 := by
  rw [bv32_add_eq_iff_sub_zero]
  have hdiff :
      msgSchedWord (w16 + dk) (w11 + d11) w3 w2 -
      msgSchedWord w16 w11 w3 w2 =
      d11 + ds1 w16 dk := by
    simp only [msgSchedWord, ds1]
    have h : ∀ (s1' s1 w11 d11 s0 w2 : BitVec 32),
        ((s1' + (w11 + d11) + s0 + w2) - (s1 + w11 + s0 + w2)) =
        d11 + (s1' - s1) := by
      intro s1' s1 w11 d11 s0 w2
      have hlhs : s1' + (w11 + d11) + s0 + w2 =
          (s1 + w11 + s0 + w2) + (d11 + (s1' - s1)) := by
        symm
        calc (s1 + w11 + s0 + w2) + (d11 + (s1' - s1))
            = (s1 + (s1' - s1)) + (w11 + d11) + s0 + w2 := by
              simp only [BitVec.add_assoc, BitVec.add_comm, bv32_add_left_comm]
          _ = s1' + (w11 + d11) + s0 + w2 := by
              rw [BitVec.add_comm s1 (s1' - s1), BitVec.sub_add_cancel]
      rw [hlhs, BitVec.add_comm, BitVec.add_sub_cancel]
    exact h _ _ _ _ _ _
  rw [hdiff]

/-- `t = 21` (`F_6`) schedule cancellation when `W'[14] = W[14] + dw14`, `W'[6] = W[6] + dw6`. -/
theorem r40_t21_f6_iff (w19 w14 w6 w5 dw6 dw14 : BitVec 32) :
    msgSchedWord w19 (w14 + dw14) (w6 + dw6) w5 =
    msgSchedWord w19 w14 w6 w5 ↔
    ds0 w6 dw6 = -dw14 := by
  rw [bv32_add_eq_iff_sub_zero]
  have hdiff :
      msgSchedWord w19 (w14 + dw14) (w6 + dw6) w5 -
      msgSchedWord w19 w14 w6 w5 =
      ds0 w6 dw6 + dw14 := by
    simp only [msgSchedWord, ds0]
    have h : ∀ (s1 w14 dw14 s0' s0 w5 : BitVec 32),
        ((s1 + (w14 + dw14) + s0' + w5) - (s1 + w14 + s0 + w5)) =
        (s0' - s0) + dw14 := by
      intro s1 w14 dw14 s0' s0 w5
      have hlhs : s1 + (w14 + dw14) + s0' + w5 =
          (s1 + w14 + s0 + w5) + ((s0' - s0) + dw14) := by
        symm
        calc (s1 + w14 + s0 + w5) + ((s0' - s0) + dw14)
            = s1 + (w14 + dw14) + (s0 + (s0' - s0)) + w5 := by
              simp only [BitVec.add_assoc, BitVec.add_comm, bv32_add_left_comm]
          _ = s1 + (w14 + dw14) + s0' + w5 := by
              rw [BitVec.add_comm s0 (s0' - s0), BitVec.sub_add_cancel]
      rw [hlhs, BitVec.add_comm, BitVec.add_sub_cancel]
    exact h _ _ _ _ _ _
  rw [hdiff]
  constructor
  · intro h
    have h1 := congrArg (fun v => v - dw14) h
    rw [BitVec.add_sub_cancel, BitVec.zero_sub] at h1
    exact h1
  · intro h
    rw [h, bv32_neg_add_self]

/-- Combined `W[16]` realignment theorem. -/
theorem r40_w16_realignment (w16 w11 w3 w2 w19 w14 w6 w5 dk d6 d11 dw14 : BitVec 32)
    (hw16 : ds0 w16 dk = d6)
    (hd11 : d11 = -ds1 w16 dk) :
    msgSchedWord (w16 + dk) (w11 + d11) w3 w2 = msgSchedWord w16 w11 w3 w2 ∧
    ds0 w16 dk = d6 ∧
    (msgSchedWord w19 (w14 + dw14) (w6 + d6) w5 = msgSchedWord w19 w14 w6 w5 ↔
     ds0 w6 (ds0 w16 dk) = -dw14) := by
  refine ⟨?_, hw16, ?_⟩
  · rw [r40_t18_w16_d11_cancel_iff, hd11, bv32_neg_add_self]
  · rw [r40_t21_f6_iff, hw16]

/-! ### Concrete verification checks -/

theorem r40_t27_champ2_fiber0_ok :
    ds0 0x5fa84c0d#32 0x00fe07e0#32 = 0x3fe5d000#32 ∧
    0x4bfdb85f#32 + ds1 0x5fa84c0d#32 0x00fe07e0#32 = 0#32 ∧
    ds1 0x040d9003#32 (-0x00fe07e0#32) = 0xbb144021#32 ∧
    ds0 0x4704b459#32 0xf0ffe000#32 = 0xf8ee0780#32 ∧
    ds1 0x040d9003#32 (-0x00fe07e0#32) + 0x4bfdb85f#32 + ds0 0x4704b459#32 0xf0ffe000#32 = 0#32 := by
  refine ⟨by decide, by decide, by decide, by decide, by decide⟩

/-- Concrete FIPS-180-4 SHA-256 round-0 state check on `IV_0`, `K[0]`, `W[0] = 0`. -/
theorem sha256_step_fips_round0_check :
    let iv0 : State8 :=
      { a0 := 0xa54ff53a#32, a1 := 0x3c6ef372#32, a2 := 0xbb67ae85#32, a3 := 0x6a09e667#32,
        e0 := 0x5be0cd19#32, e1 := 0x1f83d9ab#32, e2 := 0x9b05688c#32, e3 := 0x510e527f#32 }
    (sha256_step iv0 0x428a2f98#32 0#32).a3 = 0xfc08884d#32 ∧
    (sha256_step iv0 0x428a2f98#32 0#32).e3 = 0x98c7e2a2#32 := by
  refine ⟨by decide, by decide⟩

/-- Concrete instantiation of `s8_steering_left_inv` on `IV_0`, `K[0..7]`, and zero message words. -/
theorem run8_fips_zero_block_check :
    let iv0 : State8 :=
      { a0 := 0xa54ff53a#32, a1 := 0x3c6ef372#32, a2 := 0xbb67ae85#32, a3 := 0x6a09e667#32,
        e0 := 0x5be0cd19#32, e1 := 0x1f83d9ab#32, e2 := 0x9b05688c#32, e3 := 0x510e527f#32 }
    let k07 : Words8 :=
      { w0 := 0x428a2f98#32, w1 := 0x71374491#32, w2 := 0xb5c0fbcf#32, w3 := 0xe9b5dba5#32,
        w4 := 0x3956c25b#32, w5 := 0x59f111f1#32, w6 := 0x923f82a4#32, w7 := 0xab1c5ed5#32 }
    let z8 : Words8 :=
      { w0 := 0#32, w1 := 0#32, w2 := 0#32, w3 := 0#32,
        w4 := 0#32, w5 := 0#32, w6 := 0#32, w7 := 0#32 }
    steer8 iv0 (run8 iv0 k07 z8) k07 = z8 :=
  s8_steering_left_inv _ _ _

/-! ### Standard axioms audit (zero sorryAx, zero Lean.ofReduceBool) -/
#print axioms sha256_round_w_invert_iff
#print axioms sha256_round_w_left_inv
#print axioms sha256_round_w_right_inv
#print axioms s8_steering_right_inv
#print axioms s8_steering_left_inv
#print axioms s8_steering_iff
#print axioms r40_t27_sched_cancel_iff
#print axioms r40_t27_fiber_cancel_iff
#print axioms r40_t18_w16_d11_cancel_iff
#print axioms r40_t21_f6_iff
#print axioms r40_w16_realignment
#print axioms r40_t27_champ2_fiber0_ok
#print axioms sha256_step_fips_round0_check
#print axioms run8_fips_zero_block_check
