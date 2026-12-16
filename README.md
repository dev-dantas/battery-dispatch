# Battery dispatch exercise

## Summary of Approach

This package models a price-taking battery energy storage system trading across a half-hourly market (Market 1) and an hourly market (Market 2) on a unified 30-minute simulation grid using rolling 24-hour (48-step) Linear Programming via `scipy.optimize.linprog` (`HiGHS` solver). Market 2 power commitments are constrained to remain equal across each pair of 30-minute intervals within an hour, total charge and discharge power across both markets are bounded by the battery's maximum rates, state of charge is tracked with charge and discharge efficiency losses, and maximum storage capacity is updated after each window based on cycle degradation. Rather than implementing full multi-year stochastic foresight or mixed-integer binaries for every edge case, the design separates data loading, LP optimization, and independent step-by-step verification/accounting so the codebase stays clear, modular, and easy to review within the exercise scope.

## Project Structure

```text
battery-dispatch/
├── pyproject.toml
├── README.md
├── data/
│   ├── Attachment 1.xlsx
│   └── Attachment 2.xlsx
├── src/
│   └── battery_dispatch/
│       ├── __init__.py
│       ├── models.py
│       ├── io.py
│       ├── optimizer.py
│       ├── simulator.py
│       └── cli.py
└── tests/
    ├── test_io.py
    ├── test_optimizer.py
    └── test_simulator.py
```

## Setup & Reproducible Run Commands

### 1. Create and activate a Python environment (>=3.10), then install the package in editable mode:

```bash
pip install -e .
```

Tip: you can [open the project in GitHub Codespaces](https://docs.github.com/en/codespaces/developing-in-a-codespace/creating-a-codespace-for-a-repository#creating-a-codespace-for-a-repository) with an already-configured environment.

### 2. Run the dispatch simulation CLI on the provided spreadsheets:

```bash
battery-dispatch \
  --battery-file "data/Attachment 1.xlsx" \
  --prices-file "data/Attachment 2.xlsx" \
  --window-steps 48 \
  --output-csv "outputs/dispatch_schedule.csv"
  --no-warn-on-simultaneous-loading
```

### 3. Run the unit test suite:

```bash
python -m unittest discover -s tests -v
```

## Reproducible Results (2018–2020 Dataset)

Running the daily (48-step) rolling LP simulation across all 1,096 full days (52,608 half-hourly intervals from `2018-01-01` to `2020-12-31`) with initial state of charge of **0.0 MWh** and base capacity of **4.0 MWh** produces:

| Metric | Outcome | Interpretation |
| :---- | :---- | :---- |
| **Total Gross Trading Profit** | **£229,954.94** | Cumulative cash flow from charging and discharging across 2018–2020 (\~£209.81/day average). |
| **Market 1 Cash Flow (30-min)** | **£-710,346.85** | Net buyer/charging market in the LP schedule, taking advantage of lower or negative half-hourly prices. |
| **Market 2 Cash Flow (60-min)** | **£940,301.79** | Net seller/discharging market, capturing higher hourly price periods. |
| **Total Energy Charged** | **24,779.61 MWh** | Total grid energy imported across both markets over 3 years. |
| **Total Energy Discharged** | **22,363.60 MWh** | Total energy exported to the grid (\~90.25% of charged energy, matching round-trip efficiency). |
| **Estimated Equivalent Cycles** | **5,590.90 cycles** | Exceeds the 5,000\-cycle reference in Attachment 1.xlsx during the 3-year window. |
| **Final Degraded Capacity** | **3.7825 MWh** | Down from 4.0000 MWh (\~5.44% capacity fade over the run). |