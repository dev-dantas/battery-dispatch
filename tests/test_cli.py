import unittest

from battery_dispatch.cli import build_parser


class TestCli(unittest.TestCase):
    def test_simultaneous_loading_warning_defaults_to_enabled(self) -> None:
        args = build_parser().parse_args([])
        self.assertTrue(args.warn_on_simultaneous_loading)

    def test_simultaneous_loading_warning_can_be_disabled(self) -> None:
        args = build_parser().parse_args(["--no-warn-on-simultaneous-loading"])
        self.assertFalse(args.warn_on_simultaneous_loading)

if __name__ == "__main__":
    unittest.main()
