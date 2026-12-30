/-
  Formal Verification of Multi-Modal Satellite Signal Fusion and Darkness-Floor
  Underestimation in Pure Lean 4 (zero external dependencies).

  1. Precision Gain of Multi-Modal Signal Fusion (Henderson-Storeygard-Weil):
     Adding an independent daytime satellite signal with positive precision
     tau_day > 0 strictly increases total estimator precision over NTL-only
     precision tau_ntl.
  2. Darkness-Floor Underestimation Theorem:
     When nighttime lights are attenuated by power rationing (ntl_obs < ntl_true)
     while positive NTL elasticity psi_ntl > 0 holds, the NTL-only proxy strictly
     underestimates uncensored output.
  3. Monotonicity of Multi-Modal Log-Linear GDP Proxy:
     Higher daytime built-up activity (b1 < b2) strictly increases estimated GDP
     when psi_builtup > 0 and all other observables are held constant.
-/

namespace SatelliteGDP

/-- Precision Gain: combining independent NTL precision (tau_ntl) and daytime
    precision (tau_day > 0) strictly improves total precision. -/
theorem multimodal_precision_strictly_higher
    (tau_ntl tau_day : Nat)
    (h_day : 0 < tau_day) :
    tau_ntl < tau_ntl + tau_day := by
  omega

/-- Darkness-Floor Underestimation: if observed NTL is attenuated below true
    activity (ntl_obs < ntl_true) and psi_ntl > 0, NTL-only output is strictly
    lower than uncensored output. -/
theorem darkness_floor_underestimates
    (base psi_ntl ntl_obs ntl_true : Int)
    (h_psi : 0 < psi_ntl)
    (h_att : ntl_obs < ntl_true) :
    base + psi_ntl * ntl_obs < base + psi_ntl * ntl_true := by
  have hmul : psi_ntl * ntl_obs < psi_ntl * ntl_true :=
    Int.mul_lt_mul_of_pos_left h_att h_psi
  omega

/-- Daytime Built-Up Monotonicity: holding NTL, NDVI, and Thermal fixed,
    expanding daytime built-up footprint strictly raises estimated output. -/
theorem builtup_monotone_positive
    (rest psi_builtup b1 b2 : Int)
    (h_psi : 0 < psi_builtup)
    (h_b : b1 < b2) :
    rest + psi_builtup * b1 < rest + psi_builtup * b2 := by
  have hmul : psi_builtup * b1 < psi_builtup * b2 :=
    Int.mul_lt_mul_of_pos_left h_b h_psi
  omega

end SatelliteGDP
