"""
A/B Testing & Causal Inference Toolkit

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - standard_normal_cdf
import math
import numpy as np

def standard_normal_cdf(z):
    # P(Z <= z) = 0.5 * (1 + erf(z / sqrt(2)))
    if np.isscalar(z):
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))

# Step 2 - standard_normal_ppf
def standard_normal_ppf(p):
    """Return z such that Phi(z) = p for p in (0, 1)."""
    
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in the open interval (0, 1)")

    # Coefficients for the Acklam rational approximation
    a = [
        -3.969683028665376e+01,
         2.209460984245205e+02,
        -2.759285104469687e+02,
         1.383577518672690e+02,
        -3.066479806614716e+01,
         2.506628277459239e+00
    ]

    b = [
        -5.447609879822406e+01,
         1.615858368580409e+02,
        -1.556989798598866e+02,
         6.680131188771972e+01,
        -1.328068155288572e+01
    ]

    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
         4.374664141464968e+00,
         2.938163982698783e+00
    ]

    d = [
         7.784695709041462e-03,
         3.224671290700398e-01,
         2.445134137142996e+00,
         3.754408661907416e+00
    ]

    # Breakpoints for the lower and upper tails
    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        # Lower tail
        q = math.sqrt(-2.0 * math.log(p))
        return (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )

    if p > p_high:
        # Upper tail
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )

    # Central region
    q = p - 0.5
    r = q * q

    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )

# Step 3 - pooled_proportion
def pooled_proportion(successes_a, total_a, successes_b, total_b):
    """Compute the pooled success proportion across two groups."""
    if total_a <= 0 or total_b <= 0:
        raise ValueError("Group totals must be positive.")

    pooled = (successes_a + successes_b) / (total_a + total_b)

    return float(pooled)

# Step 4 - pooled_standard_error
def pooled_standard_error(pooled_p, total_a, total_b):
    """Standard error of the difference in two proportions under the pooled null."""
    if total_a <= 0 or total_b <= 0:
        raise ValueError("Sample sizes must be positive.")

    return math.sqrt(
        pooled_p * (1.0 - pooled_p) *
        (1.0 / total_a + 1.0 / total_b)
    )

# Step 5 - two_proportion_z_statistic
def two_proportion_z_statistic(p_a, p_b, pooled_se):
    """Return the z-statistic for a two-proportion test."""
    if pooled_se <= 0:
        raise ValueError("Pooled standard error must be positive.")

    return float((p_b - p_a) / pooled_se)

# Step 6 - two_sided_p_value
def two_sided_p_value(z):
    """Return the two-sided p-value for a standard normal z-statistic."""
    return float(2.0 * (1.0 - standard_normal_cdf(abs(z))))

# Step 7 - unpooled_standard_error
def unpooled_standard_error(successes_a, total_a, successes_b, total_b):
    """Return the unpooled standard error of the difference between two proportions."""
    if total_a <= 0 or total_b <= 0:
        raise ValueError("Sample sizes must be positive.")

    p_a = successes_a / total_a
    p_b = successes_b / total_b

    return float(math.sqrt(
        p_a * (1.0 - p_a) / total_a
        + p_b * (1.0 - p_b) / total_b
    ))

# Step 8 - confidence_interval_from_se
def confidence_interval_from_se(point_estimate, standard_error, confidence_level):
    """Return a two-sided normal-approximation confidence interval."""
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1.")

    if standard_error < 0:
        raise ValueError("standard_error must be non-negative.")

    alpha = 1.0 - confidence_level
    critical_value = standard_normal_ppf(1.0 - alpha / 2.0)

    margin_of_error = critical_value * standard_error

    lower = point_estimate - margin_of_error
    upper = point_estimate + margin_of_error

    return float(lower), float(upper)

# Step 9 - required_sample_size_per_variant
def required_sample_size_per_variant(
    baseline_rate,
    minimum_detectable_effect,
    alpha,
    power
):
    """Return the minimum required sample size per variant."""
    if not 0.0 < baseline_rate < 1.0:
        raise ValueError("baseline_rate must be between 0 and 1.")

    if minimum_detectable_effect <= 0:
        raise ValueError("minimum_detectable_effect must be positive.")

    if baseline_rate + minimum_detectable_effect > 1.0:
        raise ValueError("baseline_rate + minimum_detectable_effect must be <= 1.")

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1.")

    if not 0.0 < power < 1.0:
        raise ValueError("power must be between 0 and 1.")

    p_a = baseline_rate
    p_b = baseline_rate + minimum_detectable_effect

    # Critical values for a two-sided test and the desired power.
    z_alpha = standard_normal_ppf(1.0 - alpha / 2.0)
    z_power = standard_normal_ppf(power)

    # Pooled variance under the null hypothesis.
    pooled_p = (p_a + p_b) / 2.0
    pooled_variance = 2.0 * pooled_p * (1.0 - pooled_p)

    # Unpooled variance under the alternative hypothesis.
    alternative_variance = (
        p_a * (1.0 - p_a)
        + p_b * (1.0 - p_b)
    )

    effect = p_b - p_a

    n = (
        (
            z_alpha * math.sqrt(pooled_variance)
            + z_power * math.sqrt(alternative_variance)
        )
        / effect
    ) ** 2

    return int(math.ceil(n))

# Step 10 - statistical_power
def statistical_power(sample_size_per_variant, baseline_rate, effect_size, alpha):
    """Return the power of a two-proportion z-test for the given design."""
    if sample_size_per_variant <= 0:
        raise ValueError("sample_size_per_variant must be positive.")

    if not 0.0 < baseline_rate < 1.0:
        raise ValueError("baseline_rate must be between 0 and 1.")

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1.")

    alternative_rate = baseline_rate + effect_size

    if not 0.0 <= alternative_rate <= 1.0:
        raise ValueError(
            "baseline_rate + effect_size must be between 0 and 1."
        )

    n = float(sample_size_per_variant)

    # Use the absolute effect size so that positive and negative
    # effects have the same statistical power.
    effect = abs(effect_size)

    # Pooled proportion under the null hypothesis.
    pooled_p = (baseline_rate + alternative_rate) / 2.0

    # Standard error of the difference under the pooled null.
    pooled_se = math.sqrt(
        pooled_p * (1.0 - pooled_p) * (2.0 / n)
    )

    # Critical value for a two-sided test.
    z_critical = standard_normal_ppf(1.0 - alpha / 2.0)

    # Standardized effect under the alternative.
    z_effect = effect / pooled_se

    # Probability of exceeding the critical value in the
    # direction of the true effect.
    power = 1.0 - standard_normal_cdf(z_critical - z_effect)

    return float(power)

# Step 11 - chi_square_statistic
def chi_square_statistic(observed_counts, expected_counts):
    """Return the Pearson chi-square statistic comparing observed to expected counts."""
    observed = np.asarray(observed_counts, dtype=float)
    expected = np.asarray(expected_counts, dtype=float)

    if observed.ndim != 1 or expected.ndim != 1:
        raise ValueError("Inputs must be 1-D array-like values.")

    if len(observed) != len(expected):
        raise ValueError("Observed and expected counts must have the same length.")

    if np.any(observed < 0) or np.any(expected < 0):
        raise ValueError("Counts must be nonnegative.")

    if np.any(expected == 0):
        raise ValueError("Expected counts must be positive.")

    return float(np.sum((observed - expected) ** 2 / expected))

# Step 12 - sample_ratio_mismatch_check
def sample_ratio_mismatch_check(observed_counts, expected_ratios, alpha):
    """Return chi-square SRM diagnostic results for two variants."""
    observed = np.asarray(observed_counts, dtype=float)
    ratios = np.asarray(expected_ratios, dtype=float)

    if observed.shape != (2,) or ratios.shape != (2,):
        raise ValueError("observed_counts and expected_ratios must each have length 2.")

    if np.any(observed < 0):
        raise ValueError("observed_counts must be nonnegative.")

    if np.any(ratios <= 0):
        raise ValueError("expected_ratios must be positive.")

    if not math.isclose(float(np.sum(ratios)), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("expected_ratios must sum to 1.")

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1.")

    total_observed = float(np.sum(observed))
    expected_counts = total_observed * ratios

    # Pearson chi-square statistic.
    chi_square = chi_square_statistic(observed, expected_counts)

    # For chi-square with 1 degree of freedom:
    # P(X >= x) = 2 * [1 - Phi(sqrt(x))].
    p_value = 2.0 * (
        1.0 - standard_normal_cdf(math.sqrt(chi_square))
    )

    # Guard against tiny floating-point excursions outside [0, 1].
    p_value = max(0.0, min(1.0, float(p_value)))

    return {
        "chi_square": float(chi_square),
        "p_value": p_value,
        "srm_detected": bool(p_value < alpha),
    }

# Step 13 - bonferroni_correction
def bonferroni_correction(p_values, alpha):
    """Return a boolean array indicating Bonferroni-significant p-values."""
    p_values = np.asarray(p_values, dtype=float)

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1.")

    if p_values.ndim != 1:
        raise ValueError("p_values must be a 1-D array-like.")

    if np.any((p_values < 0.0) | (p_values > 1.0)):
        raise ValueError("p-values must be between 0 and 1.")

    m = len(p_values)

    if m == 0:
        return np.array([], dtype=bool)

    return p_values <= alpha / m

# Step 14 - benjamini_hochberg_correction
def benjamini_hochberg_correction(p_values, alpha):
    """Return a boolean array marking BH-significant hypotheses at level alpha."""
    p_values = np.asarray(p_values, dtype=float)

    if p_values.ndim != 1:
        raise ValueError("p_values must be a 1-D array-like.")

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1.")

    if np.any((p_values < 0.0) | (p_values > 1.0)):
        raise ValueError("p-values must be between 0 and 1.")

    m = len(p_values)

    if m == 0:
        return np.array([], dtype=bool)

    # Sort p-values while keeping track of their original positions.
    order = np.argsort(p_values)
    sorted_p = p_values[order]

    # BH thresholds: (i / m) * alpha, where i starts at 1.
    ranks = np.arange(1, m + 1)
    thresholds = (ranks / m) * alpha

    # Find the largest rank satisfying p_(i) <= (i/m) * alpha.
    significant = sorted_p <= thresholds

    if not np.any(significant):
        return np.zeros(m, dtype=bool)

    max_rank = np.max(np.where(significant)[0])

    # Every hypothesis up to the largest qualifying rank is rejected.
    rejected_sorted = np.zeros(m, dtype=bool)
    rejected_sorted[:max_rank + 1] = True

    # Restore the original input order.
    result = np.zeros(m, dtype=bool)
    result[order] = rejected_sorted

    return result

# Step 15 - group_mean_change
def group_mean_change(pre_outcomes, post_outcomes):
    """Return the change in mean outcome from the pre-period to the post-period."""
    pre = np.asarray(pre_outcomes, dtype=float)
    post = np.asarray(post_outcomes, dtype=float)

    if pre.ndim != 1 or post.ndim != 1:
        raise ValueError("Inputs must be 1-D array-like values.")

    if len(pre) == 0 or len(post) == 0:
        raise ValueError("Inputs must not be empty.")

    return float(np.mean(post) - np.mean(pre))

# Step 16 - difference_in_differences_simple
def difference_in_differences_simple(
    treated_pre,
    treated_post,
    control_pre,
    control_post
):
    """Return the simple difference-in-differences estimate."""
    treated_change = group_mean_change(treated_pre, treated_post)
    control_change = group_mean_change(control_pre, control_post)

    return float(treated_change - control_change)

# Step 17 - build_did_design_matrix
def build_did_design_matrix(treatment_indicator, post_indicator):
    """Return the DiD design matrix [intercept, treatment, post, treatment*post]."""
    treatment = np.asarray(treatment_indicator, dtype=float)
    post = np.asarray(post_indicator, dtype=float)

    if treatment.ndim != 1 or post.ndim != 1:
        raise ValueError("Inputs must be 1-D array-like values.")

    if len(treatment) != len(post):
        raise ValueError("Indicators must have the same length.")

    return np.column_stack([
        np.ones(len(treatment)),
        treatment,
        post,
        treatment * post
    ])

# Step 18 - ols_normal_equations
def ols_normal_equations(design_matrix, outcomes):
    """Fit OLS using the normal equations and return the coefficient vector."""
    X = np.asarray(design_matrix, dtype=float)
    y = np.asarray(outcomes, dtype=float)

    if X.ndim != 2:
        raise ValueError("design_matrix must be 2-D.")

    if y.ndim != 1:
        raise ValueError("outcomes must be 1-D.")

    if X.shape[0] != len(y):
        raise ValueError("design_matrix and outcomes must have the same number of rows.")

    # Normal equations:
    # beta = (X^T X)^(-1) X^T y
    #
    # solve() is preferred to explicitly computing the inverse because
    # it is numerically more stable.
    return np.linalg.solve(X.T @ X, X.T @ y)

# Step 19 - did_effect_from_regression
def did_effect_from_regression(treatment_indicator, post_indicator, outcomes):
    """Estimate the DiD treatment effect via OLS."""
    X = build_did_design_matrix(treatment_indicator, post_indicator)
    coefficients = ols_normal_equations(X, outcomes)

    return float(coefficients[3])

# Step 20 - fit_synthetic_control_weights
def fit_synthetic_control_weights(
    treated_pre,
    donor_pre,
    num_iterations=5000,
    learning_rate=0.01
):
    """Fit non-negative donor weights that sum to 1."""
    treated = np.asarray(treated_pre, dtype=float)
    donors = np.asarray(donor_pre, dtype=float)

    if treated.ndim != 1:
        raise ValueError("treated_pre must be 1-D.")

    if donors.ndim != 2:
        raise ValueError("donor_pre must be 2-D.")

    if donors.shape[0] != len(treated):
        raise ValueError(
            "donor_pre and treated_pre must have the same number of pre-periods."
        )

    if donors.shape[1] == 0:
        raise ValueError("donor_pre must contain at least one donor.")

    if num_iterations <= 0:
        raise ValueError("num_iterations must be positive.")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    n_donors = donors.shape[1]

    # Initialize at the center of the simplex.
    weights = np.full(n_donors, 1.0 / n_donors)

    # Project a vector onto the probability simplex:
    # w_i >= 0 and sum(w_i) = 1.
    def project_simplex(v):
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, len(v) + 1)
        rho = np.nonzero(u - cssv / ind > 0)[0][-1]
        theta = cssv[rho] / (rho + 1.0)
        return np.maximum(v - theta, 0.0)

    # Minimize ||donor_pre @ w - treated_pre||^2
    # using projected gradient descent.
    for _ in range(num_iterations):
        prediction = donors @ weights
        residual = prediction - treated

        gradient = 2.0 * (donors.T @ residual)

        weights = weights - learning_rate * gradient
        weights = project_simplex(weights)

    return weights

# Step 21 - synthetic_control_effect
def synthetic_control_effect(treated_post, donor_post, weights):
    """Build the synthetic counterfactual, gaps, and average treatment effect."""
    treated = np.asarray(treated_post, dtype=float)
    donors = np.asarray(donor_post, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if treated.ndim != 1:
        raise ValueError("treated_post must be 1-D.")

    if donors.ndim != 2:
        raise ValueError("donor_post must be 2-D.")

    if weights.ndim != 1:
        raise ValueError("weights must be 1-D.")

    if donors.shape[0] != len(treated):
        raise ValueError(
            "donor_post and treated_post must have the same number of periods."
        )

    if donors.shape[1] != len(weights):
        raise ValueError(
            "Number of donor columns must match the number of weights."
        )

    # Synthetic counterfactual for each post-period.
    synthetic = donors @ weights

    # Treatment effect (gap) for each post-period.
    gap = treated - synthetic

    # Average treatment effect across the post-period.
    average_effect = float(np.mean(gap))

    return {
        "synthetic": synthetic,
        "gap": gap,
        "average_effect": average_effect,
    }

# Step 22 - ship_decision
def ship_decision(primary_result, guardrail_results):
    """Return the final ship/no-ship decision based on primary and guardrail metrics."""

    # The primary metric must be statistically significant.
    if primary_result["p_value"] >= primary_result["alpha"]:
        return {
            "ship": False,
            "reason": "primary metric not significant"
        }

    # The primary metric must have a positive effect.
    if primary_result["effect"] <= 0:
        return {
            "ship": False,
            "reason": "primary metric effect not positive"
        }

    # No guardrail may be significantly harmed.
    for i, guardrail in enumerate(guardrail_results):
        if guardrail["p_value"] < guardrail["alpha"]:
            effect = guardrail["effect"]
            harm_direction = guardrail["harm_direction"]

            if (
                (harm_direction == "negative" and effect < 0)
                or
                (harm_direction == "positive" and effect > 0)
            ):
                return {
                    "ship": False,
                    "reason": f"guardrail {i} harmed"
                }

    return {
        "ship": True,
        "reason": "ship"
    }

