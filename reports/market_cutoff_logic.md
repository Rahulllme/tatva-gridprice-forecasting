DAM Forecast Setup
Market Nature

Next-day electricity market with 15-minute delivery blocks.

Prediction Timestamp

Forecast generated before DAM gate closure (~12 PM previous day).

Allowed Data
historical DAM prices,
historical GDAM prices,
historical RTM prices,
lag features,
rolling statistics,
historical weather,
weather forecasts,
historical demand/supply values.

Forbidden Data-

future DAM MCP,
future RTM sessions,
actual future weather,
future bids/MCV values,
any post-cutoff information.

Forecast Horizon-

Next-day 15-minute blocks.

-------------------------------------------------------------------------------------

GDAM Forecast Setup
Market Nature

Renewable-focused day-ahead market with solar/non-solar/hydro participation.

Prediction Timestamp

Forecast generated before GDAM gate closure (~12 PM previous day).

Allowed Data
historical GDAM prices,
DAM historical prices,
RTM historical prices,
renewable mix statistics,
weather forecasts,
lag and rolling features.

Forbidden Data-

future renewable bid composition,
future DAM/RTM outcomes,
actual future weather,
future cleared market values.

Forecast Horizon

Next-day 15-minute blocks.

--------------------------------------------------------------------

RTM Forecast Setup
Market Nature

Intraday balancing market with 48 sessions per day and 15-minute delivery blocks.

Prediction Timestamp

Forecast generated before RTM session gate closure (~1 hour before delivery).

Allowed Data
latest DAM prices,
latest GDAM prices,
previous RTM sessions,
latest weather forecasts,
recent rolling volatility/spread features.
Forbidden Data
future RTM sessions,
future market-cleared prices,
actual future weather,
post-gate-closure information.
Forecast Horizon

Very short-term intraday forecasting.