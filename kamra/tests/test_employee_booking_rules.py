"""Unit tests for Employee Agent (IRC-A) booking guardrails:
- Point A: Never auto-apply rate_plan (e.g. Booking +20%) on IRC-A quote / create_booking.
- Point C: Detect closed Holiday Package conflicts on IRC-A create_booking and allow
  explicit staff override when a positive agreed_rate is supplied.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import types
import unittest


class _AttrDict(dict):
	__getattr__ = dict.get

	def __setattr__(self, k, v):
		self[k] = v

	def as_dict(self):
		return dict(self)


class _ValidationError(Exception):
	pass


class _PermissionError(Exception):
	pass


def _install_stubs():
	saved = {}
	mod_names = (
		"frappe",
		"frappe.utils",
		"kamra.localization",
		"kamra.assistant_privacy",
		"kamra.authz",
		"kamra.llm_compat",
		"kamra.mcp_tools",
		"kamra.guest_contact",
		"kamra.booking_refs",
		"kamra.savings",
	)
	for name in mod_names:
		saved[name] = sys.modules.get(name)

	frappe = types.ModuleType("frappe")
	frappe.ValidationError = _ValidationError
	frappe.PermissionError = _PermissionError
	frappe._ = lambda s: s
	frappe._dict = lambda d=None, **kw: _AttrDict(**(d or {}), **kw)
	frappe.flags = _AttrDict(kamra_agent_call=None)
	frappe.local = _AttrDict(request=None, form_dict={}, kamra_chat_bookings={}, kamra_chat_refs=[], kamra_chat_quote=None)
	frappe.session = _AttrDict(user="Administrator")
	frappe.conf = {}
	frappe.get_roles = lambda *a, **k: ["System Manager", "Revenue Manager", "Front Desk"]
	frappe.as_json = lambda obj, **k: json.dumps(obj, default=str)
	frappe.parse_json = lambda s: json.loads(s) if isinstance(s, str) else s
	frappe.get_cached_value = lambda *a, **k: "BRL"
	frappe.get_request_header = lambda h: (frappe.local.request or {}).get(h)
	frappe.logger = lambda *a, **k: _AttrDict(
		info=lambda *a, **k: None,
		warning=lambda *a, **k: None,
		error=lambda *a, **k: None,
	)

	def _throw(msg, exc=_ValidationError, title=None):
		raise exc(msg)

	frappe.throw = _throw
	frappe.db = _AttrDict(
		exists=lambda *a, **k: False,
		get_value=lambda *a, **k: None,
		count=lambda *a, **k: 0,
	)
	frappe.whitelist = lambda *a, **k: (lambda fn: fn) if not (len(a) == 1 and callable(a[0]) and not k) else a[0]

	# Configurable fake DB rows for Season and Holiday Package
	frappe._fake_seasons = []
	frappe._fake_packages = []

	def _get_all(doctype, filters=None, fields=None, order_by=None):
		if doctype == "Season":
			return list(frappe._fake_seasons)
		if doctype == "Holiday Package":
			return [p for p in frappe._fake_packages if not p.get("disabled")]
		return []

	frappe.get_all = _get_all

	utils = types.ModuleType("frappe.utils")

	def _getdate(v):
		if isinstance(v, dt.date):
			return v
		return dt.date.fromisoformat(str(v)[:10])

	utils.getdate = _getdate
	utils.add_days = lambda d, n: str(_getdate(d) + dt.timedelta(days=int(n)))
	utils.date_diff = lambda a, b: (_getdate(a) - _getdate(b)).days
	utils.cint = lambda v: int(v or 0)
	utils.flt = lambda v, p=None: float(v or 0)
	utils.nowdate = lambda: "2026-12-21"
	utils.now_datetime = lambda: dt.datetime(2026, 12, 21, 18, 0, 0)
	utils.add_to_date = lambda d, **kw: d
	frappe.utils = utils

	loc = types.ModuleType("kamra.localization")
	loc.default_currency = lambda *a, **k: "BRL"
	loc.pack_for = lambda *a, **k: _AttrDict()
	loc.money_text = lambda prop, v: f"R${v:,.2f}"

	priv = types.ModuleType("kamra.assistant_privacy")
	priv.processor_disclosure = lambda *a, **k: ""
	priv.scrub_for_llm = lambda d, **k: d

	authz = types.ModuleType("kamra.authz")
	authz.require_perm = lambda *a, **k: (lambda fn: fn)

	compat = types.ModuleType("kamra.llm_compat")
	compat.chat_payload = lambda *a, **k: {}
	compat.retry_chat_payload = lambda *a, **k: None

	mcp = types.ModuleType("kamra.mcp_tools")
	mcp.MEAL_PLAN_PARAM = {"type": "string"}
	mcp.RATE_PLAN_PARAM = {"type": "string"}
	mcp.ROOM_TYPE_PARAM = {"type": "string"}
	mcp.is_replay = lambda res: False

	gc = types.ModuleType("kamra.guest_contact")
	gc.drop_masked = lambda d: dict(d)
	gc.for_viewer = lambda d: d

	brefs = types.ModuleType("kamra.booking_refs")
	brefs.resolve_room_type = lambda prop, rt: f"{prop}-{rt}" if rt and not str(rt).startswith(prop) else rt

	savings = types.ModuleType("kamra.savings")
	savings.log_action = lambda *a, **k: None

	sys.modules["frappe"] = frappe
	sys.modules["frappe.utils"] = utils
	sys.modules["kamra.localization"] = loc
	sys.modules["kamra.assistant_privacy"] = priv
	sys.modules["kamra.authz"] = authz
	sys.modules["kamra.llm_compat"] = compat
	sys.modules["kamra.mcp_tools"] = mcp
	sys.modules["kamra.guest_contact"] = gc
	sys.modules["kamra.booking_refs"] = brefs
	sys.modules["kamra.savings"] = savings
	return frappe, saved


class EmployeeBookingRulesTests(unittest.TestCase):
	@classmethod
	def setUpClass(cls):
		cls.frappe, cls._saved = _install_stubs()
		for m in ("kamra.pricing", "kamra.assistant"):
			sys.modules.pop(m, None)
		import kamra.pricing as pricing
		import kamra.assistant as assistant
		cls.pricing = pricing
		cls.assistant = assistant

	@classmethod
	def tearDownClass(cls):
		for m in ("kamra.pricing", "kamra.assistant"):
			sys.modules.pop(m, None)
		for name, prev in cls._saved.items():
			if prev is None:
				sys.modules.pop(name, None)
			else:
				sys.modules[name] = prev

	def setUp(self):
		self.frappe.local.request = {"X-From-IRCA": "true"}
		self.frappe.local.form_dict = {}
		self.frappe.local.kamra_chat_bookings = {}
		self.frappe.local.kamra_chat_refs = []
		self.frappe.local.kamra_chat_quote = None
		self.frappe._fake_seasons = []
		self.frappe._fake_packages = [
			_AttrDict(
				name="PKG-00001",
				package_name="Holiday Special",
				room_type=None,
				start_date="2026-12-30",
				end_date="2027-01-03",
				package_nights=3,
				minimum_nights=3,
				non_refundable=1,
				advance_percent=50.0,
				priority=20,
				disabled=0,
			)
		]

	def test_point_a_irca_strips_rate_plan_on_create_booking_and_quote(self):
		captured = {}

		def _fake_create_booking(**kwargs):
			captured["create"] = dict(kwargs)
			return {"reservation": "RES-2026-99999", "status": "Confirmed"}

		def _fake_quote(**kwargs):
			captured["quote"] = dict(kwargs)
			return {"amount_after_tax": 600.0, "nights": 2, "currency": "BRL"}

		orig_resolve = self.assistant._resolve
		try:
			self.assistant._resolve = lambda fn_name: _fake_create_booking if fn_name == "create_booking" else _fake_quote

			# IRC-A quote strips rate_plan
			self.assistant._run_tool(
				"quote",
				{
					"room_type": "std",
					"check_in_date": "2026-12-26",
					"check_out_date": "2026-12-28",
					"adults": 2,
					"rate_plan": "Booking",
				},
				"Test Hotel",
			)
			self.assertNotIn("rate_plan", captured["quote"])

			# IRC-A create_booking strips rate_plan
			self.assistant._run_tool(
				"create_booking",
				{
					"room_type": "std",
					"check_in_date": "2026-12-30",
					"check_out_date": "2027-01-02",
					"guest_name": "Test Guest",
					"adults": 2,
					"rate_plan": "Booking",
				},
				"Test Hotel",
			)
			self.assertNotIn("rate_plan", captured["create"])

			# Non-IRC-A call still preserves explicit rate_plan
			self.frappe.local.request = {}
			self.assistant._run_tool(
				"create_booking",
				{
					"room_type": "std",
					"check_in_date": "2026-12-26",
					"check_out_date": "2026-12-27",
					"guest_name": "Direct Guest",
					"adults": 2,
					"rate_plan": "CorpPlan",
				},
				"Test Hotel",
			)
			self.assertEqual(captured["create"].get("rate_plan"), "CorpPlan")
		finally:
			self.assistant._resolve = orig_resolve

	def test_point_c_closed_package_conflict_for_short_or_partial_stay_under_irca(self):
		called = []
		orig_resolve = self.assistant._resolve
		try:
			self.assistant._resolve = lambda fn_name: lambda **kw: called.append(kw) or {"reservation": "RES-1"}

			# 1-night stay touching closed 3-night package -> returns conflict without creating
			res_short = self.assistant._run_tool(
				"create_booking",
				{
					"room_type": "std",
					"check_in_date": "2027-01-02",
					"check_out_date": "2027-01-03",
					"guest_name": "Guest Short",
					"adults": 2,
				},
				"Test Hotel",
			)
			self.assertEqual(len(called), 0)
			self.assertFalse(res_short["created"])
			self.assertTrue(res_short["conflict"])
			self.assertEqual(res_short["conflict_type"], "closed_holiday_package")
			self.assertEqual(res_short["package_nights"], 3)
			self.assertEqual(res_short["requested_nights"], 1)

			# 3-night stay with only 2 nights inside package window (02/01..05/01) -> also asks confirmation + nightly rate
			res_partial = self.assistant._run_tool(
				"create_booking",
				{
					"room_type": "std",
					"check_in_date": "2027-01-02",
					"check_out_date": "2027-01-05",
					"guest_name": "Guest Partial",
					"adults": 2,
				},
				"Test Hotel",
			)
			self.assertEqual(len(called), 0)
			self.assertTrue(res_partial["conflict"])
			self.assertEqual(res_partial["conflict_type"], "closed_holiday_package")
			self.assertEqual(res_partial["nights_inside_package"], 2)

			# Full 3-night stay inside package window (30/12..02/01) -> books normally without conflict
			res_full = self.assistant._run_tool(
				"create_booking",
				{
					"room_type": "std",
					"check_in_date": "2026-12-30",
					"check_out_date": "2027-01-02",
					"guest_name": "Guest Full",
					"adults": 2,
				},
				"Test Hotel",
			)
			self.assertEqual(len(called), 1)
			self.assertEqual(res_full["reservation"], "RES-1")
		finally:
			self.assistant._resolve = orig_resolve

	def test_point_c_irca_override_with_agreed_rate_passes_override_package(self):
		captured = {}
		orig_resolve = self.assistant._resolve
		try:
			def _fake_create(**kw):
				captured.update(kw)
				return {"reservation": "RES-OVERRIDE"}

			self.assistant._resolve = lambda fn_name: _fake_create

			res = self.assistant._run_tool(
				"create_booking",
				{
					"room_type": "std",
					"check_in_date": "2027-01-02",
					"check_out_date": "2027-01-03",
					"guest_name": "Guest Override",
					"adults": 2,
					"agreed_rate": 320,
					"rate_plan": "Booking",
				},
				"Test Hotel",
			)
			self.assertEqual(res["reservation"], "RES-OVERRIDE")
			self.assertEqual(captured["agreed_rate"], 320)
			self.assertTrue(captured["override_package"])
			self.assertNotIn("rate_plan", captured)
		finally:
			self.assistant._resolve = orig_resolve

	def test_stay_season_rules_ignore_holiday_package_flag(self):
		# With ignore_holiday_package=False, package imposes minimum_nights=3
		rules_default = self.pricing.stay_season_rules("Test Hotel", "2027-01-02", "2027-01-03", "Test Hotel-std")
		self.assertEqual(rules_default["minimum_nights"], 3)
		self.assertEqual(rules_default["package"], "Holiday Special")

		# With ignore_holiday_package=True, package minimum_nights is bypassed
		rules_override = self.pricing.stay_season_rules(
			"Test Hotel", "2027-01-02", "2027-01-03", "Test Hotel-std",
			ignore_holiday_package=True,
		)
		self.assertEqual(rules_override["minimum_nights"], 0)
		self.assertIsNone(rules_override["package"])

		# Season minimum_nights is still respected when ignore_holiday_package=True
		self.frappe._fake_seasons = [
			_AttrDict(
				season_name="High Season",
				start_date="2027-01-01",
				end_date="2027-01-10",
				days_of_week=None,
				minimum_nights=2,
				non_refundable=0,
				full_payment=0,
				no_small_group=0,
				is_holiday=0,
				advance_percent=0,
			)
		]
		rules_with_season = self.pricing.stay_season_rules(
			"Test Hotel", "2027-01-02", "2027-01-03", "Test Hotel-std",
			ignore_holiday_package=True,
		)
		self.assertEqual(rules_with_season["minimum_nights"], 2)
		self.assertEqual(rules_with_season["season"], "High Season")


if __name__ == "__main__":
	unittest.main()
