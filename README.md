# A/B Testing & Causal Inference Toolkit

Build an end-to-end experimentation toolkit that covers proportion tests, sample sizing, multiple-testing corrections, and quasi-experimental estimators like difference-in-differences and synthetic control. The result is a practical decision engine for shipping product changes with statistical rigor.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** standard_normal_cdf
- [x] **2.** standard_normal_ppf
- [x] **3.** pooled_proportion
- [x] **4.** pooled_standard_error
- [x] **5.** two_proportion_z_statistic
- [x] **6.** two_sided_p_value
- [x] **7.** unpooled_standard_error
- [x] **8.** confidence_interval_from_se
- [x] **9.** required_sample_size_per_variant
- [x] **10.** statistical_power
- [x] **11.** chi_square_statistic
- [x] **12.** sample_ratio_mismatch_check
- [x] **13.** bonferroni_correction
- [x] **14.** benjamini_hochberg_correction
- [x] **15.** group_mean_change
- [x] **16.** difference_in_differences_simple
- [x] **17.** build_did_design_matrix
- [x] **18.** ols_normal_equations
- [x] **19.** did_effect_from_regression
- [x] **20.** fit_synthetic_control_weights
- [x] **21.** synthetic_control_effect
- [x] **22.** ship_decision

## Results

```
Required per-variant sample size: 3841
Observed rates: A=0.1008 (n=3841), B=0.1234 (n=3841)
SRM chi-square=0.0000, mismatch_detected=False
Primary test: z=3.1465, p=0.0017
95% CI for lift (B-A): [0.0086, 0.0368]
Achieved power at MDE: 0.7999
Guardrail p-values: [0.012, 0.2, 0.045, 0.6]
Bonferroni significant: [ True False False False]
BH-FDR significant:    [ True False False False]
DiD (simple means): 1.7000
DiD (OLS interaction coef): 1.7000
Synthetic control weights: [0.269 0.391 0.34 ]
Synthetic control average post-period effect: 1.0275
Ship decision: {'ship': True, 'reason': 'ship'}
```
