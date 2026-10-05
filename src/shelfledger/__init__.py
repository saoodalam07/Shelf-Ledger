"""A fake store, fake people and fake cameras that test the ledger against known truth."""

from shelfledger.simulator.campaign import DayResult, Summary, run_campaign, run_day
from shelfledger.simulator.model import NoiseConfig
from shelfledger.simulator.referee import Scorecard
from shelfledger.simulator.scenarios import SCENARIOS

__all__ = [
    "SCENARIOS",
    "DayResult",
    "NoiseConfig",
    "Scorecard",
    "Summary",
    "run_campaign",
    "run_day",
]
