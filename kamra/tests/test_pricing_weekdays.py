"""Unit tests for multilingual days_of_week resolution and season pricing."""

from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys
import types
import unittest
from decimal import Decimal


class _AttrDict(dict):
	__getattr__ = dict.get

	def as_dict(self):
		return dict(self)



_STUBBED: dict[str, types.ModuleType | None] = {}


def _install_frappe_stubs() -> None:
	if "frappe" in sys.modules:
		return

	frappe_mod = types.ModuleType("frappe")
	frappe_mod._ = lambda s: s
	frappe_mod._dict = _AttrDict
	frappe_mod.local = types.SimpleNamespace()
	frappe_mod.throw = lambda msg, *a, **kw: (_ for _ in ()).throw(ValueError(msg))

	utils_mod = types.ModuleType("frappe.utils")

	def _getdate(val):
		if isinstance(val, dt.date):
			return val
		return dt.date.fromisoformat(str(val)[:10])

	utils_mod.getdate = _getdate
	utils_mod.add_days = lambda d, n: (_getdate(d) + dt.timedelta(days=int(n))).isoformat()
	utils_mod.date_diff = lambda a, b: (_getdate(a) - _getdate(b)).days
	utils_mod.cint = lambda v: int(float(v or 0))
	utils_mod.flt = lambda v: float(v or 0)
	utils_mod.nowdate = lambda: dt.date.today().isoformat()

	loc_mod = types.ModuleType("kamra.localization")
	loc_mod.default_currency = lambda *a, **kw: "BRL"
	loc_mod.pack_for = lambda *a, **kw: None

	for name, mod in (("frappe", frappe_mod), ("frappe.utils", utils_mod), ("kamra.localization", loc_mod)):
		_STUBBED[name] = sys.modules.get(name)
		sys.modules[name] = mod


_install_frappe_stubs()
from kamra import pricing  # noqa: E402


def tearDownModule() -> None:  # noqa: N802
	for name, orig in _STUBBED.items():
		if orig is None:
			sys.modules.pop(name, None)
		else:
			sys.modules[name] = orig


class PricingWeekdaysTests(unittest.TestCase):
	def test_days_cover_supports_english_portuguese_spanish_and_shorthands(self):
		# Portuguese weekend / midweek from Pousada Costa do Mar production seasons
		self.assertTrue(pricing.days_cover("dom, seg, ter, qua", "sun"))
		self.assertTrue(pricing.days_cover("dom, seg, ter, qua", "wed"))
		self.assertFalse(pricing.days_cover("dom, seg, ter, qua", "fri"))

		self.assertTrue(pricing.days_cover("qui, sex, sab", "thu"))
		self.assertTrue(pricing.days_cover("qui, sex, sab", "fri"))
		self.assertTrue(pricing.days_cover("qui, sex, sab", "sat"))
		self.assertFalse(pricing.days_cover("qui, sex, sab", "sun"))

		# Spanish with accents and mixed separators
		self.assertTrue(pricing.days_cover("lun, mié, sáb", "wed"))
		self.assertTrue(pricing.days_cover("lun, mié, sáb", "sat"))
		self.assertFalse(pricing.days_cover("lun, mié, sáb", "fri"))

		# English & shorthands
		self.assertTrue(pricing.days_cover("fri, sat", "fri"))
		self.assertFalse(pricing.days_cover("fri, sat", "thu"))
		self.assertTrue(pricing.days_cover("weekend", "sun"))
		self.assertFalse(pricing.days_cover("weekend", "mon"))
		self.assertTrue(pricing.days_cover("weekday", "tue"))
		self.assertFalse(pricing.days_cover("weekday", "sat"))
		self.assertTrue(pricing.days_cover("", "fri"))
		self.assertTrue(pricing.days_cover(None, "fri"))

	def test_canonical_days_of_week_normalizes_and_orders(self):
		self.assertEqual(pricing.canonical_days_of_week("qui, sex, sab"), "thu, fri, sat")
		self.assertEqual(pricing.canonical_days_of_week("dom, seg, ter, qua"), "mon, tue, wed, sun")
		self.assertEqual(pricing.canonical_days_of_week("lun, mar, mié, jue, vie, sáb, dom"), "")
		self.assertEqual(pricing.canonical_days_of_week("todos"), "")
		self.assertEqual(pricing.canonical_days_of_week(""), "")

	def test_a_range_or_unknown_day_is_refused_not_cut_short(self):
		for bad in ("mon-fri", "fri, sat-sun", "Funday"):
			with self.subTest(bad), self.assertRaises(Exception):
				pricing.canonical_days_of_week(bad)
		self.assertEqual(pricing.canonical_days_of_week("segunda-feira, weekend"), "mon, sat, sun")

	def test_saved_day_ranges_expand_to_day_lists(self):
		self.assertEqual(pricing.expand_day_ranges("mon-fri"), "mon, tue, wed, thu, fri")
		self.assertEqual(pricing.expand_day_ranges("Fri - Mon"), "fri, sat, sun, mon")
		self.assertEqual(pricing.expand_day_ranges("lun-vie, dom"), "mon, tue, wed, thu, fri, dom")
		self.assertEqual(pricing.expand_day_ranges("segunda-feira-quarta-feira"), "mon, tue, wed")
		self.assertEqual(pricing.expand_day_ranges("sat-sat"), "sat")
		self.assertIsNone(pricing.expand_day_ranges("mon-funday"))
		self.assertEqual(pricing.canonical_days_of_week(pricing.expand_day_ranges("fri-mon")),
		                 "mon, fri, sat, sun")


	def test_apply_season_percent_amount_and_absolute_without_name_error(self):
		pct = types.SimpleNamespace(adjustment_type="Percent", adjustment_value=50)
		amt = types.SimpleNamespace(adjustment_type="Amount", adjustment_value=80)
		abs_s = types.SimpleNamespace(adjustment_type="Absolute", adjustment_value=350)

		self.assertEqual(pricing.apply_season(None, Decimal("200")), Decimal("200"))
		self.assertEqual(pricing.apply_season(pct, Decimal("200")), Decimal("300"))
		self.assertEqual(pricing.apply_season(amt, Decimal("200")), Decimal("280"))
		self.assertEqual(pricing.apply_season(abs_s, Decimal("200")), Decimal("350"))

	def test_percent_season_applies_to_base_plus_extra_adults_and_children(self):
		rt = _AttrDict(
			base_occupancy=2,
			base_price=200,
			single_occupancy_price=0,
			extra_adult_price=100,
			child_price=100,
			adults_capacity=4,
			children_capacity=4,
			children_within_base_occupancy=0,
			small_group_max_adults=0,
			small_group_price_per_adult=0,
			small_group_days=None,
		)
		base_2 = pricing.occupancy_rate(rt, 2, 0)
		base_2_1child = pricing.occupancy_rate(rt, 2, 1)
		season_50 = types.SimpleNamespace(adjustment_type="Percent", adjustment_value=50)
		self.assertEqual(base_2, Decimal("200"))
		self.assertEqual(base_2_1child, Decimal("300"))
		self.assertEqual(pricing.apply_season(season_50, base_2), Decimal("300"))
		self.assertEqual(pricing.apply_season(season_50, base_2_1child), Decimal("450"))

	def test_seasoned_rate_extra_adult_and_child_overrides(self):
		rt = _AttrDict(
			name="Hotel-std",
			base_occupancy=2,
			base_price=200,
			single_occupancy_price=0,
			extra_adult_price=100,
			child_price=100,
			adults_capacity=4,
			children_capacity=4,
			children_within_base_occupancy=0,
			small_group_max_adults=0,
			small_group_price_per_adult=0,
			small_group_days=None,
		)

		# Percent 50% without overrides -> scales base + extra adult + child
		pct_plain = _AttrDict(adjustment_type="Percent", adjustment_value=50, extra_adult_price=0, child_price=0)
		self.assertEqual(pricing.seasoned_rate(pct_plain, rt, 3, 1), Decimal("600"))

		# Percent 50% with both overrides -> base*1.5 + explicit overrides
		pct_both = _AttrDict(adjustment_type="Percent", adjustment_value=50, extra_adult_price=120, child_price=80)
		self.assertEqual(pricing.seasoned_rate(pct_both, rt, 2, 0), Decimal("300"))
		self.assertEqual(pricing.seasoned_rate(pct_both, rt, 3, 0), Decimal("420"))
		self.assertEqual(pricing.seasoned_rate(pct_both, rt, 2, 1), Decimal("380"))
		self.assertEqual(pricing.seasoned_rate(pct_both, rt, 3, 1), Decimal("500"))

		# Percent 50% with only child override -> (base + extra_adult)*1.5 + child_override
		pct_child_only = _AttrDict(adjustment_type="Percent", adjustment_value=50, extra_adult_price=0, child_price=80)
		self.assertEqual(pricing.seasoned_rate(pct_child_only, rt, 3, 1), Decimal("530"))

		# Absolute 350 without overrides -> flat 350
		abs_plain = _AttrDict(adjustment_type="Absolute", adjustment_value=350, extra_adult_price=0, child_price=0)
		self.assertEqual(pricing.seasoned_rate(abs_plain, rt, 2, 0), Decimal("350"))
		self.assertEqual(pricing.seasoned_rate(abs_plain, rt, 3, 1), Decimal("350"))

		# Absolute 350 with overrides -> flat base 350 + explicit overrides
		abs_both = _AttrDict(adjustment_type="Absolute", adjustment_value=350, extra_adult_price=120, child_price=80)
		self.assertEqual(pricing.seasoned_rate(abs_both, rt, 2, 0), Decimal("350"))
		self.assertEqual(pricing.seasoned_rate(abs_both, rt, 3, 0), Decimal("470"))
		self.assertEqual(pricing.seasoned_rate(abs_both, rt, 3, 1), Decimal("550"))

		# Amount +50 with extra_adult override 120 -> 200+50 + 120 = 370
		amt_override = _AttrDict(adjustment_type="Amount", adjustment_value=50, extra_adult_price=120, child_price=0)
		self.assertEqual(pricing.seasoned_rate(amt_override, rt, 3, 0), Decimal("370"))

	def test_season_doctype_has_extra_adult_and_child_fields(self):
		path = pathlib.Path(__file__).resolve().parents[1] / "kamra" / "doctype" / "season" / "season.json"
		data = json.loads(path.read_text(encoding="utf-8"))
		self.assertIn("extra_adult_price", data["field_order"])
		self.assertIn("child_price", data["field_order"])
		fieldnames = {f["fieldname"] for f in data["fields"]}
		self.assertIn("extra_adult_price", fieldnames)
		self.assertIn("child_price", fieldnames)


if __name__ == "__main__":
	unittest.main()
