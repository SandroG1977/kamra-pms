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
	frappe.generate_hash = lambda length=32: "testtoken"[:length]
	_cache_store = {}
	frappe.cache = _AttrDict(
		set_value=lambda k, v, expires_in_sec=None: _cache_store.__setitem__(k, v),
		get_value=lambda k, expires=False: _cache_store.get(k),
		delete=lambda k: bool(_cache_store.pop(k, None) is not None),
		make_key=lambda k: k,
	)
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

			# Non-IRC-A confirmed call still preserves explicit rate_plan
			self.frappe.local.request = {}
			self.frappe.flags.kamra_chat_confirmed = True
			try:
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
			finally:
				self.frappe.flags.kamra_chat_confirmed = False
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

	def test_stay_season_rules_skip_package_minimum_flag(self):
		# With skip_package_minimum=False, package imposes minimum_nights=3
		rules_default = self.pricing.stay_season_rules("Test Hotel", "2027-01-02", "2027-01-03", "Test Hotel-std")
		self.assertEqual(rules_default["minimum_nights"], 3)
		self.assertEqual(rules_default["package"], "Holiday Special")

		# With skip_package_minimum=True, only package minimum_nights is bypassed; package terms stay
		rules_override = self.pricing.stay_season_rules(
			"Test Hotel", "2027-01-02", "2027-01-03", "Test Hotel-std",
			skip_package_minimum=True,
		)
		self.assertEqual(rules_override["minimum_nights"], 0)
		self.assertEqual(rules_override["package"], "Holiday Special")

		# Season minimum_nights is still respected when skip_package_minimum=True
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
			skip_package_minimum=True,
		)
		self.assertEqual(rules_with_season["minimum_nights"], 2)
		self.assertEqual(rules_with_season["season"], "High Season")

	def test_assistant_forwards_multi_room_args_to_mcp_api_without_local_math(self):
		captured = {}
		orig_resolve = self.assistant._resolve
		try:
			def _fake_create(**kw):
				captured.update(kw)
				return {
					"multi_room": True,
					"rooms_booked": 2,
					"adults_per_room": [3, 2],
					"total_guests": 5,
					"total_amount": 500.0,
					"currency": "BRL",
					"reservations": [
						{"reservation": "RES-1", "room": "101", "adults": 3},
						{"reservation": "RES-2", "room": "102", "adults": 2},
					],
				}

			self.assistant._resolve = lambda fn_name: _fake_create

			res = self.assistant._run_tool(
				"create_booking",
				{
					"room_type": "std",
					"check_in_date": "2026-12-26",
					"check_out_date": "2026-12-27",
					"guest_name": "Grupo Cinco",
					"rooms": 2,
					"total_adults": 5,
				},
				"Test Hotel",
			)
			# Assistant forwards raw values straight to MCP/API without splitting locally
			self.assertEqual(captured["rooms"], 2)
			self.assertEqual(captured["total_adults"], 5)
			self.assertNotIn("adults", captured)
			self.assertTrue(res["multi_room"])
			self.assertEqual(res["rooms_booked"], 2)
			self.assertEqual(res["adults_per_room"], [3, 2])
		finally:
			self.assistant._resolve = orig_resolve

	def test_mcp_resolve_multi_room_occupancy_and_tool_schemas(self):
		import ast
		from pathlib import Path

		# Verify MCP tool definitions declare rooms, total_adults, total_children on quote & create_booking
		mcp_src = (Path(__file__).resolve().parents[1] / "mcp_tools.py").read_text()
		for tool_name in ('"quote"', '"create_booking"'):
			idx = mcp_src.index(tool_name)
			snippet = mcp_src[idx:idx + 1800]
			for param in ('"rooms"', '"total_adults"', '"total_children"'):
				self.assertIn(param, snippet, f"{param} missing from MCP tool {tool_name}")

		# Extract and test pure deterministic helpers from kamra/api.py
		api_src = (Path(__file__).resolve().parents[1] / "api.py").read_text()
		tree = ast.parse(api_src)
		target_funcs = [
			n for n in tree.body
			if isinstance(n, ast.FunctionDef) and n.name in ("_split_even", "resolve_multi_room_occupancy")
		]
		self.assertEqual(len(target_funcs), 2)
		mod_ast = ast.Module(body=target_funcs, type_ignores=[])
		ns = {"frappe": self.frappe, "cint": lambda v: int(v or 0)}
		orig_get_value = self.frappe.db.get_value
		try:
			self.frappe.db.get_value = lambda doctype, name, fields=None, as_dict=False: _AttrDict(
				adults_capacity=4, children_capacity=2, max_extra_beds=1, max_total_occupants=5
			)
			exec(compile(mod_ast, "kamra/api.py", "exec"), ns)
			resolve = ns["resolve_multi_room_occupancy"]

			# 4 suítes casal with no guest count -> MCP applies default 2/room, group_cap=16
			p1 = resolve("Test Hotel", "std", rooms=4)
			self.assertEqual(p1["per_room_adults"], [2, 2, 2, 2])
			self.assertEqual(p1["total_guests"], 8)
			self.assertEqual(p1["group_adults_capacity"], 16)
			self.assertTrue(p1["assumed_default_occupancy"])

			# 2 rooms, total_adults=5 -> MCP splits deterministically to [3, 2]
			p2 = resolve("Test Hotel", "std", rooms=2, total_adults=5)
			self.assertEqual(p2["per_room_adults"], [3, 2])
			self.assertEqual(p2["total_guests"], 5)
			self.assertFalse(p2["assumed_default_occupancy"])

			# Defensive fallback: combined adults=8 with rooms=4 exceeds unit_cap=4 -> [2, 2, 2, 2]
			p3 = resolve("Test Hotel", "std", rooms=4, adults=8)
			self.assertEqual(p3["per_room_adults"], [2, 2, 2, 2])
			self.assertEqual(p3["total_guests"], 8)

			# Fewer adults than rooms fails deterministically
			with self.assertRaises(self.frappe.ValidationError):
				resolve("Test Hotel", "std", rooms=2, total_adults=1)
		finally:
			self.frappe.db.get_value = orig_get_value

	def test_irca_staff_single_room_extra_bed_auto_populates_over_capacity_reason(self):
		captured = []
		orig_resolve = self.assistant._resolve
		orig_get_value = self.frappe.db.get_value
		try:
			def _fake_get_value(doctype, name, fields=None, as_dict=False):
				if doctype == "Room Type":
					return _AttrDict(adults_capacity=4, children_capacity=2, max_extra_beds=1, max_total_occupants=5)
				return None

			self.frappe.db.get_value = _fake_get_value
			self.assistant._resolve = lambda fn_name: lambda **kw: captured.append(dict(kw)) or {"reservation": "RES-EXTRA"}

			# IRC-A staff booking 5 adults in a 4+1 room auto-populates over_capacity_reason
			self.assistant._run_tool(
				"create_booking",
				{
					"room_type": "std",
					"check_in_date": "2026-12-26",
					"check_out_date": "2026-12-27",
					"guest_name": "Familia Grande",
					"adults": 5,
				},
				"Test Hotel",
			)
			self.assertTrue(captured[-1].get("over_capacity_reason"))

			# Non-IRC-A confirmed call does NOT auto-populate over_capacity_reason
			self.frappe.local.request = {}
			self.frappe.flags.kamra_chat_confirmed = True
			try:
				self.assistant._run_tool(
					"create_booking",
					{
						"room_type": "std",
						"check_in_date": "2026-12-26",
						"check_out_date": "2026-12-27",
						"guest_name": "Familia Grande Direct",
						"adults": 5,
					},
					"Test Hotel",
				)
			finally:
				self.frappe.flags.kamra_chat_confirmed = False
			self.assertNotIn("over_capacity_reason", captured[-1])
		finally:
			self.assistant._resolve = orig_resolve
			self.frappe.db.get_value = orig_get_value

	def test_non_irca_unconfirmed_create_booking_waits_for_confirmation(self):
		self.frappe.local.request = {}
		self.frappe.flags.kamra_chat_confirmed = False
		called = []
		orig_resolve = self.assistant._resolve
		try:
			self.assistant._resolve = lambda fn_name: lambda **kw: called.append(kw) or {"reservation": "RES-NO"}
			res = self.assistant._run_tool(
				"create_booking",
				{
					"room_type": "std",
					"check_in_date": "2026-12-26",
					"check_out_date": "2026-12-27",
					"guest_name": "Direct Chat Guest",
					"adults": 2,
				},
				"Test Hotel",
			)
			self.assertEqual(res.get("status"), "awaiting_confirmation")
			self.assertEqual(called, [])
		finally:
			self.assistant._resolve = orig_resolve


if __name__ == "__main__":
	unittest.main()
