from __future__ import annotations

import argparse
from pathlib import Path

from battery_dispatch.io import load_aligned_market_series, load_battery_config
from battery_dispatch.simulator import export_schedule_csv, run_rolling_simulation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="battery-dispatch",
        description="Simulates the optimal dispatch of a battery in two wholesale markets.",
    )
    parser.add_argument(
        "--battery-file",
        type=Path,
        default=Path("data/Attachment 1.xlsx"),
        help="Path to the file containing the battery parameters.",
    )
    parser.add_argument(
        "--prices-file",
        type=Path,
        default=Path("data/Attachment 2.xlsx"),
        help="Path to the file containing half-hourly and hourly prices.",
    )
    parser.add_argument(
        "--window-steps",
        type=int,
        default=48,
        help="Number of 30-minute intervals per optimization window (48 = 1 day).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/dispatch_schedule.csv"),
        help="Output path for the CSV containing the results.",
    )
    parser.add_argument(
        "--no-warn-on-simultaneous-loading",
        dest="warn_on_simultaneous_loading",
        action="store_false",
        help="Disable the simultaneous charging and discharging warning.",
    )
    parser.set_defaults(warn_on_simultaneous_loading=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    config = load_battery_config(args.battery_file)
    series = load_aligned_market_series(args.prices_file)
    df, summary = run_rolling_simulation(
        series=series,
        config=config,
        window_steps=args.window_steps,
        warn_on_simultaneous_loading=args.warn_on_simultaneous_loading,
    )
    csv_path = export_schedule_csv(df, args.output_csv)

    print("=== Simulation Summary ===")
    print(f"Total profit (£):            {summary.total_profit_gbp:,.2f}")
    print(f"Market 1 Revenue (£):      {summary.revenue_m1_gbp:,.2f}")
    print(f"Market 2 Revenue (£):      {summary.revenue_m2_gbp:,.2f}")
    print(f"Charged energy (MWh):    {summary.total_charged_mwh:,.2f}")
    print(f"Discharged energy (MWh): {summary.total_discharged_mwh:,.2f}")
    print(f"Estimated cycles:           {summary.estimated_cycles:,.2f}")
    print(f"Final capacity (MWh):     {summary.final_capacity_mwh:,.4f}")
    print(f"CSV exported to:         {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())