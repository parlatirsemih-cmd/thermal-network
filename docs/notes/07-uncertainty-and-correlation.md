# 7. Uncertainty and model correlation

[Chapter 6](06-enclosure-radiation.md) predicts 302.33 K for a heater.
How precise is that answer? Start with a narrower question. If the
heater power, support conductance and surface finish vary within stated
ranges, how much does the calculated temperature move?

This is a forward problem. The second half of this chapter goes in the
other direction. Given a set of temperatures, which model parameters
could have produced them? A separate heating schedule will test how
well those fitted parameters predict another run.

## 7.1 Give each input a meaning

Use the illustrative values in `examples/enclosure_uncertainty.py`.
Each independent input is uniform on the interval from its nominal
value minus the half-width to its nominal value plus the half-width.

| Input | Nominal | Half-width | Unit |
|---|---:|---:|---|
| Heater power $Q$ | 4.00 | 0.20 | W |
| Support conductance $G$ | 0.100 | 0.010 | W/K |
| Heater emissivity $\varepsilon$ | 0.80 | 0.04 | 1 |

A symmetric uniform deviation of half-width $a$ has zero mean. Integrating
its square gives the variance and hence the standard uncertainty.

```math
u^2=\frac{1}{2a}\int_{-a}^{a} x^2\,dx=\frac{a^2}{3},
\qquad u=\frac{a}{\sqrt{3}}.
```

A tolerance gives limits. Choosing a uniform density and independence
adds assumptions. Record the source, units and operating conditions of
each input. If several surfaces share a coating uncertainty, pass the
same draw to all of them. Separate draws would describe a different
physical model. Check the entire interval, especially for emissivities
near zero or one.

## 7.2 Differentiate the heat balance

Write the equilibrium from chapter 6 as $b(T,Q,G,\varepsilon)=0$.

```math
b=G(T-T_b)+\sigma R(\varepsilon)(T^4-T_b^4)-Q,
\qquad D=\frac{\partial b}{\partial T}=G+4\sigma R T^3 .
```

The slope $D$ has units W/K. A change in one input $x$ has to be
balanced by a change in temperature, so
$D\,dT+(\partial b/\partial x)\,dx=0$. From chapter 6,
$dR/d\varepsilon=R^2/(A_1\varepsilon^2)$. The three derivatives are

```math
\frac{\partial T}{\partial Q}=\frac{1}{D},\qquad
\frac{\partial T}{\partial G}=-\frac{T-T_b}{D},\qquad
\frac{\partial T}{\partial\varepsilon}=
-\frac{\sigma (T^4-T_b^4)R^2}{D A_1\varepsilon^2}.
```

The derivatives have different units. Multiply each by the corresponding
input standard uncertainty to compare signed temperature effects $e_i$.
The variance of a sum of independent, centred perturbations is the sum
of their variances. Keeping the linear terms gives

```math
e_i=\frac{\partial T}{\partial x_i}u_i,\qquad
u_T\simeq\sqrt{\sum_i e_i^2}.
```

| Increase by one input standard uncertainty | Local change in heater temperature |
|---|---:|
| Support conductance | −0.68390 K |
| Heater power | +0.61263 K |
| Heater emissivity | −0.23883 K |

The combined standard uncertainty is 0.94872 K. For a hotter heater
than shell, increasing support conductance provides a stronger cooling
path. Measuring that conductance more precisely would reduce the largest
contribution under these assumptions. If the goal is to lower temperature,
changing the nominal conductance is a separate engineering decision.

The implementation estimates each derivative by a central difference.
V-24 uses 1% of the corresponding half-width on either side of nominal,
and tests also use 0.5%. Repeat at several spacings for a new model.
For a peak over time, the location of the peak may move or switch
between two local maxima. Inspect the histories when the slopes vary.

## 7.3 Run the forward model many times

Run `python examples/enclosure_uncertainty.py` from the repository root.
With 1,024 draws and seed 1107, the sample standard deviation is about
0.965 K. The empirical 5th and 95th percentiles are about 300.83 K and
303.99 K. They refer to this input distribution. The power limits,
boundary temperature and physical model were all chosen for this exercise.

To judge a sampled result, repeat with more draws and different seeds.
Compare percentiles as well as means. Record failed draws and check
their inputs. The library refuses to summarise a selection containing
a failed draw. Dropping such cases could hide the tail of interest.

For the 3U example, the hot, cold and survival runs use the same parameter
draws. A given row then represents one set of hardware assumptions in three
environments. Preserve those rows when comparing results. The scenario
selection, time step, panel resolution and ray count each need their
own checks. V-23 separately tests sampling against an analytic variance.

## 7.4 Infer two parameters from a temperature history

Switch to S-01, a heated plate in vacuum. Here $G$ is total mount
conductance and $\varepsilon$ is the emitting face's emissivity.
Four sensor patches report area averages once per second from 0 to
180 s. A separate finite-element model supplies the synthetic histories.
The 384-cell nodal model has to reproduce these observations after
correction for the known sensor offsets.

For a good observation $y_k$ after correction, predicted temperature
$T_k(p)$ and common noise standard deviation $s=0.05$ K, use

```math
p=(G,\varepsilon),\qquad r_k=\frac{y_k-T_k(p)}{s},\qquad
\min_{p_{\min}\le p\le p_{\max}}\frac{1}{2}\sum_k r_k^2 .
```

The optimiser sees dimensionless residuals. The CSV reports store
temperature differences in kelvin. A positive residual means the model
ran cold. A shared noise scale changes the objective's scale without
changing its mathematical minimiser.

- **Fit.** Use only the 6 W pulse lasting 60 s and its subsequent cooling.
  Exclude three missing readings and one suspect value. Keep the 720
  remaining readings at their original timestamps. The study bounds
  are 0.05 to 0.60 W/K for $G$ and 0.10 to 1.00 for $\varepsilon$.
- **Predict.** Freeze both estimates. Compute the second history for
  8 W from 15 to 45 s and 4 W from 90 to 135 s, with power off elsewhere.
  Then compare to the reserved readings.
- **Audit.** Compare against the generating parameters. A separate
  noiseless test uses the same forward and inverse discretisation to
  isolate errors in the inverse implementation.

At seed 901 the estimates are 0.24858 W/K and 0.81564. The generating
values were 0.25 W/K and 0.80. A small temperature error alone would
not guarantee the recovery of both parameters.

## 7.5 Can the data distinguish the parameters?

If a change in $G$ produces almost the same temperature history as a
change in $\varepsilon$, changing them in opposite directions can leave
the fit nearly unchanged. Calculate the Jacobian of the normalised
residuals and multiply each column by its parameter's allowed range.
This expresses a perturbation as a fraction of that range.

A singular value decomposition finds the combinations of inputs to
which these residuals are most and least sensitive. Their singular
values are 931.76 and 130.66 for this fit. Their ratio, 7.13, depends
on the chosen scaling. Both directions are resolved locally. The
noise-only parameter correlation is −0.796, consistent with compensation
between the two heat-loss paths. This local calculation cannot exclude
another optimum elsewhere. An active bound can also make an estimate
look more stable than the data justify.

The independent-input model of section 7.1 would discard this correlation.
Do not feed the two fitted standard deviations into independent uniforms
and call the result a predictive interval.

## 7.6 Inspect the errors in time

![Heater predictions and signed errors in both S-01 profiles](../images/s01_fit.png)

The plotted histories show the heater region. The RMS values under
the panels pool all four regions. With the same fitted parameters, the
two-pulse RMS falls from 0.18331 to 0.05840 K. At 36 s the heater
temperature is still overpredicted by 0.208 K. A per-reading limit
would need a different check.

In the single-pulse case, consecutive heater errors have correlation
0.50. At fixed parameters, refining the calibration mesh from 384 to
864 cells reduces this to 0.20. Heater RMS drops from 0.07675 to
0.05666 K. This points to a spatial contribution. Model discrepancy
is missing from the noise-only parameter uncertainties. The two
synthetic profiles also share geometry and modelling assumptions.
Hardware performance remains an open question.

To reproduce the study follow the
[calibration commands](https://github.com/parlatirsemih-cmd/thermal-network#fit-a-thermal-model-and-predict-a-second-run).
Keep a fresh prediction profile if the residuals guide later tuning.

## Exercises

1. Halve the conductance half-width in the sphere example. Estimate the
   new combined uncertainty by changing just one effect, then rerun.
2. Suppose two observations are made at exactly the same steady state
   and location. How many independent parameter directions can their
   two identical sensitivity rows resolve?
3. Inspect the lower right panel of the figure. Where does a signed
   error persist across multiple samples? Propose a calculation that
   changes one numerical assumption without changing the fit.

## Reading

- [NIST Technical Note 1297, Appendix A](https://physics.nist.gov/cuu/pdf/tn1297.pdf)
  gives the first-order propagation law including covariance terms.
- D-032 to D-036 in the repository decision log document the distributions,
  plate comparison, data contract, fitting protocol and worked example.
- [Back to chapter 6](06-enclosure-radiation.md) · [All chapters](../index.md)
