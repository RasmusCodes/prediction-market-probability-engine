# Study V, first run: INVALID (kept for the record)

Run `V-2026-12-12-8bd36d86` (2026-12-12 16:11 UTC, commit e05a429) used the price-history response's final
observation as the Polymarket price at the decision time. For a settled market that point carries the settlement
price, so these numbers measure settlement, not forecasts. See the "Correction 2" item of Addendum V in
`docs/PREREGISTRATION.md`. The reported result is the re-run in `results/venues/`.
