import unittest
from datetime import datetime
from unittest import mock

from web.api import schedule
from web.api.watch import TSX_TZ

FRIDAY_6PM = {"enabled": True, "weekday": 4, "hour": 18, "quick": False, "tickers": []}


def at(day: str, hour: int) -> datetime:
    return datetime.strptime(day, "%Y-%m-%d").replace(hour=hour, tzinfo=TSX_TZ)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.saved = {}
        patches = [
            mock.patch.object(schedule.store, "_read", side_effect=lambda _: self.saved.get("state")),
            mock.patch.object(schedule.store, "_write", side_effect=lambda _, data: self.saved.update(state=data)),
            mock.patch.object(schedule.store, "list_runs", return_value=[]),
            mock.patch.object(schedule.store, "latest_analyses", return_value=[{"ticker": "RY.TO"}]),
            mock.patch.object(schedule.runner, "create_run", return_value={"id": "run-1"}),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_waits_for_the_weekly_slot(self):
        self.assertIsNone(schedule.tick(at("2026-12-18", 17)))  # Friday before 18:00
        self.assertEqual(schedule.tick(at("2026-12-18", 18))["id"], "run-1")
        schedule.runner.create_run.assert_called_once_with([{"ticker": "RY.TO", "company": None}], None, False)

    def test_runs_once_per_week_and_catches_up_after_a_missed_slot(self):
        self.assertIsNotNone(schedule.tick(at("2026-12-19", 9)))  # server was off Friday evening
        self.assertIsNone(schedule.tick(at("2026-12-20", 9)))
        self.assertIsNotNone(schedule.tick(at("2026-12-25", 18)))

    def test_never_competes_with_an_active_run_or_runs_when_disabled(self):
        schedule.store.list_runs.return_value = [{"status": "running"}]
        self.assertIsNone(schedule.tick(at("2026-12-18", 19)))
        schedule.store.list_runs.return_value = []
        self.saved["state"] = {"settings": {"enabled": False}}
        self.assertIsNone(schedule.tick(at("2026-12-18", 19)))

    def test_next_due_moves_a_week_after_running(self):
        state = {"settings": FRIDAY_6PM}
        self.assertEqual(schedule.next_due(at("2026-12-16", 9), state), at("2026-12-18", 18))
        state["last_week"] = "2026-W51"
        self.assertEqual(schedule.next_due(at("2026-12-19", 9), state), at("2026-12-25", 18))


if __name__ == "__main__":
    unittest.main()
