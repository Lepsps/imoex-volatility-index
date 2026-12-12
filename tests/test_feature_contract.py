import unittest
from datetime import date, timedelta

from imoex.market.iss import DailyPrice
from imoex.ml.features import build_features


class FeatureContract(unittest.TestCase):
    def test_longest_window_needs_twenty_three_closes(self):
        rows = [
            DailyPrice(
                date(2024, 1, 1) + timedelta(days=day),
                "SNDX",
                3,
                "test",
                100.0,
                100.0,
                100.0,
                100.0,
            )
            for day in range(23)
        ]
        result = build_features(rows)
        self.assertTrue(result["rms_22"].iloc[:22].isna().all())
        self.assertEqual(result["rms_22"].iloc[22], 0.0)


def test_complete_snapshot_ignores_external_calendar(tmp_path, monkeypatch):
    import json

    from imoex.market.download import save_snapshot
    from imoex.ml.features import main

    path = tmp_path / "full.csv"
    output = tmp_path / "features.csv"
    rows = [
        DailyPrice(
            date(2024, 1, 1) + timedelta(days=i),
            "SNDX",
            3,
            "test",
            100.0,
            101.0,
            99.0,
            100.0,
        )
        for i in range(32)
    ]
    save_snapshot(path, rows, {"expected_calendar_supplied": True})
    monkeypatch.setattr(
        "sys.argv",
        [
            "features.py",
            "--snapshot",
            str(path),
            "--calendar",
            str(tmp_path / "absent.csv"),
            "--output",
            str(output),
        ],
    )
    main()
    assert (
        json.loads(output.with_suffix(".meta.json").read_text())["calendar_sha256"]
        is None
    )
