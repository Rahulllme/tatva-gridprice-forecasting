weekly features made the performance worse, added more noice instead of contributing

added is_low_solar because residual analysis showed high spread when solar was low

used huber regression (robust to spikes)

model performance improved after removing leakage and adding robust regression, remaining error is concentrated in spike regimes, so moving on to toward regime based modeling

Aggressive spike detection degrades performance due to false positives, while conservative spike correction improves prediction stability.

Simple models fail to capture spike regimes. Introducing a spike aware hybrid approach improves prediction performance under realistic constraints.

---------------------------------------------------

for procurement-sensitive evaluation, I introduced:

spike penalties
underprediction penalties
cost-weighted errors

predicting ₹100 instead of ₹120 is much worse than predicting ₹120 instead of ₹100,
because underestimating price can cause financial loss during procurement.

----------------------------------------

Soft vs Hard switching
Hard switching

Model fully selects one regime:

if spike:
   use spike model
else:
   use normal model

Very aggressive.

Soft switching

Blend predictions probabilistically:

0.7 normal + 0.3 spike

This is smoother and usually more stable.

------------------------------------------------------

P50

Median/central estimate.

P90

Upper confidence region.

If:

P50 = 120
P90 = 180

it means:

high uncertainty exists toward upper prices.

This is useful operationally because electricity spikes are risky.

------------------------------------------------------------------------

Good calibration means:

spikes actually happen ~x% of the time in such cases.

Bad calibration means:

probabilities are unreliable.

Calibration matters because:
your model is not only predicting prices,
it is predicting confidence.

------------------------------------------

In Quantile forecasting, during stable regions:

the band is narrower.

and during sharp upward movements/spikes:

the band becomes wider.

--------------------

The shaded area:

P50 → P90

represents:

plausible upper-range forecast uncertainty.

If the interval becomes large:

model is less confident,
future prices are more uncertain.

Electricity markets naturally behave like this during:

demand surges,
renewable fluctuations,
scarcity conditions.

-----------------------------

Why do quantile bands widen near spikes?

Because the model becomes less certain.

Stable market:

P50 ≈ P90

Volatile market:

P50 << P90

So widening bands indicate:

increasing forecast uncertainty.

That is desirable behavior.

----------------------------------



