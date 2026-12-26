"""Unit tests for deterministic bulk room blocking, listing, and unblocking
helpers and API endpoints in kamra/api.py."""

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
		"kamra.authz",
		"kamra.crs",
		"kamra.csrf",
		"kamra.day_use",
		"kamra.install",
		"kamra.pricing",
		"kamra.savings",
		"kamra.booking_refs",
	)
	for name in mod_names:
		saved[name] = sys.modules.get(name)

	frappe = types.ModuleType("frappe")
	frappe.ValidationError = _ValidationError
	frappe.PermissionError = _PermissionError
	frappe.DoesNotExistError = _ValidationError
	frappe._ = lambda s: s
	frappe._dict = lambda d=None, **kw: _AttrDict(**(d or {}), **kw)
	frappe.session = _AttrDict(user="agent@unithos.com")
	frappe.flags = _AttrDict()
	frappe.local = _AttrDict(request=None, form_dict={})
	frappe.parse_json = lambda s: json.loads(s) if isinstance(s, str) else s
	frappe.as_json = lambda obj, **k: json.dumps(obj, default=str)
	frappe.whitelist = lambda *a, **k: (lambda fn: fn) if not (len(a) == 1 and callable(a[0]) and not k) else a[0]
	frappe.clear_messages = lambda: None

	def _throw(msg, exc=_ValidationError, title=None):
		raise exc(msg)

	frappe.throw = _throw

	# Fake in-memory database
	frappe._fake_rooms = []
	frappe._fake_room_types = []
	frappe._fake_blocks = []
	frappe._fake_clashes = {}  # room_name -> error msg
	frappe._commits = 0
	frappe._block_seq = 0
	frappe._audit_logs = []

	def _get_all(doctype, filters=None, fields=None, order_by=None, limit=None):
		filters = filters or {}
		if doctype == "Room":
			rows = [r for r in frappe._fake_rooms if not filters.get("property") or r["property"] == filters["property"]]
			return [_AttrDict(r) for r in rows]
		if doctype == "Room Type":
			rows = [r for r in frappe._fake_room_types if not filters.get("property") or r["property"] == filters["property"]]
			return [_AttrDict(r) for r in rows]
		if doctype == "Room Block":
			rows = []
			for b in frappe._fake_blocks:
				ok = True
				for k, v in filters.items():
					if isinstance(v, tuple):
						op, val = v
						if op == "<=" and not (str(b.get(k)) <= str(val)):
							ok = False
						elif op == ">=" and not (str(b.get(k)) >= str(val)):
							ok = False
						elif op == "in" and b.get(k) not in val:
							ok = False
					else:
						if b.get(k) != v:
							ok = False
				if ok:
					rows.append(_AttrDict(b))
			if limit:
				rows = rows[:limit]
			return rows
		return []

	frappe.get_all = _get_all

	class _FakeDoc(_AttrDict):
		def insert(self, ignore_permissions=False):
			if self.get("doctype") == "Room Block":
				clash_msg = frappe._fake_clashes.get(self.get("room"))
				if clash_msg:
					raise _ValidationError(clash_msg)
				frappe._block_seq += 1
				self["name"] = f"RB-{frappe._block_seq:04d}"
				frappe._fake_blocks.append(dict(self))
			return self

		def save(self, ignore_permissions=False):
			if self.get("doctype") == "Room Block":
				for idx, b in enumerate(frappe._fake_blocks):
					if b["name"] == self["name"]:
						frappe._fake_blocks[idx] = dict(self)
						break
			return self

	def _get_doc(arg1, arg2=None):
		if isinstance(arg1, dict):
			return _FakeDoc(arg1)
		if arg1 == "Room Block":
			for b in frappe._fake_blocks:
				if b["name"] == arg2:
					return _FakeDoc(b)
			raise _ValidationError(f"Room Block {arg2} not found")
		raise _ValidationError(f"DocType {arg1} not mocked")

	frappe.get_doc = _get_doc

	def _commit():
		frappe._commits += 1

	def _get_value(doctype, name, fieldname):
		if doctype == "Room":
			for r in frappe._fake_rooms:
				if r["name"] == name:
					return r.get(fieldname)
		return None

	frappe.db = _AttrDict(
		savepoint=lambda name: None,
		rollback=lambda save_point=None: None,
		commit=_commit,
		get_value=_get_value,
	)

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
	utils.formatdate = lambda v, *a, **k: str(v)
	utils.get_datetime = lambda v: v
	utils.nowdate = lambda: "2026-12-25"
	utils.now_datetime = lambda: dt.datetime(2026, 12, 25, 12, 0, 0)
	frappe.utils = utils

	authz = types.ModuleType("kamra.authz")
	authz.act_as = lambda *a, **k: None
	authz.assert_property_access = lambda prop: None
	authz.require_it_admin = lambda *a, **k: (lambda fn: fn)
	authz.require_perm = lambda *a, **k: (lambda fn: fn)
	authz.require_roles = lambda *a, **k: (lambda fn: fn)
	crs = types.ModuleType("kamra.crs")
	crs.assert_property_access = lambda prop: None
	csrf = types.ModuleType("kamra.csrf")
	csrf.session_csrf_token = lambda *a, **k: "tok"
	day_use = types.ModuleType("kamra.day_use")
	day_use.hhmm = lambda v: str(v)
	install = types.ModuleType("kamra.install")
	install.AGENT_EMAIL = "agent@unithos.com"
	pricing = types.ModuleType("kamra.pricing")
	pricing.price_cache = lambda *a, **k: {}
	savings = types.ModuleType("kamra.savings")
	savings.log_action = lambda *a, **k: frappe._audit_logs.append((a, k))
	booking_refs = types.ModuleType("kamra.booking_refs")
	booking_refs.resolve_room_type = lambda prop, rt, allow_disabled=False: None

	sys.modules["frappe"] = frappe
	sys.modules["frappe.utils"] = utils
	sys.modules["kamra.authz"] = authz
	sys.modules["kamra.crs"] = crs
	sys.modules["kamra.csrf"] = csrf
	sys.modules["kamra.day_use"] = day_use
	sys.modules["kamra.install"] = install
	sys.modules["kamra.pricing"] = pricing
	sys.modules["kamra.savings"] = savings
	sys.modules["kamra.booking_refs"] = booking_refs
	return frappe, saved


def _restore_stubs(saved):
	for name, mod in saved.items():
		if mod is None:
			sys.modules.pop(name, None)
		else:
			sys.modules[name] = mod


class TestRoomBlocksBulk(unittest.TestCase):
	def setUp(self):
		self.frappe, self._saved = _install_stubs()
		self.frappe._fake_room_types = [
			{"name": "PROP-STD", "property": "PROP", "room_type_name": "Standar", "code": "STD"},
			{"name": "PROP-BAL", "property": "PROP", "room_type_name": "Standar com Balcao", "code": "BAL"},
		]
		self.frappe._fake_rooms = [
			{"name": "PROP-101", "property": "PROP", "room_number": "101", "room_type": "PROP-STD"},
			{"name": "PROP-102", "property": "PROP", "room_number": "102", "room_type": "PROP-STD"},
			{"name": "PROP-103", "property": "PROP", "room_number": "103", "room_type": "PROP-BAL"},
		]
		sys.modules.pop("kamra.api", None)
		import kamra.api as api
		self.api = api

	def tearDown(self):
		sys.modules.pop("kamra.api", None)
		_restore_stubs(self._saved)

	def test_normalize_reason_aliases(self):
		self.assertEqual(self.api._normalize_room_block_reason("mantenimiento"), ("Maintenance", None))
		self.assertEqual(self.api._normalize_room_block_reason("Manutenção"), ("Maintenance", None))
		self.assertEqual(self.api._normalize_room_block_reason("reforma"), ("Maintenance", None))
		self.assertEqual(self.api._normalize_room_block_reason("uso interno"), ("House Use", None))
		self.assertEqual(self.api._normalize_room_block_reason("VIP"), ("VIP Hold", None))
		self.assertEqual(self.api._normalize_room_block_reason("dueño"), ("Owner", None))
		self.assertEqual(self.api._normalize_room_block_reason("Evento privado"), ("Other", "Evento privado"))
		self.assertEqual(self.api._normalize_room_block_reason("Evento privado", "Con nota"), ("Other", "Con nota"))

	def test_resolve_block_date_window(self):
		s, e, n = self.api._resolve_block_date_window("2026-12-26")
		self.assertEqual((str(s), str(e), n), ("2026-12-26", "2026-12-27", 1))

		s, e, n = self.api._resolve_block_date_window("2026-12-26", days=3)
		self.assertEqual((str(s), str(e), n), ("2026-12-26", "2026-12-29", 3))

		s, e, n = self.api._resolve_block_date_window("2026-12-26", duration_hours=24)
		self.assertEqual((str(s), str(e), n), ("2026-12-26", "2026-12-27", 1))

		s, e, n = self.api._resolve_block_date_window("2026-12-26", duration_hours=30)
		self.assertEqual((str(s), str(e), n), ("2026-12-26", "2026-12-28", 2))

		s, e, n = self.api._resolve_block_date_window("2026-12-26", to_date="2026-12-26")
		self.assertEqual((str(s), str(e), n), ("2026-12-26", "2026-12-27", 1))

		with self.assertRaises(_ValidationError):
			self.api._resolve_block_date_window("2026-12-26", to_date="2026-12-25")

	def test_resolve_target_rooms(self):
		all_r = self.api._resolve_block_target_rooms("PROP", room="ALL")
		self.assertEqual(len(all_r), 3)

		omitted = self.api._resolve_block_target_rooms("PROP")
		self.assertEqual(len(omitted), 3)

		single = self.api._resolve_block_target_rooms("PROP", room="102")
		self.assertEqual([r["name"] for r in single], ["PROP-102"])

		by_type = self.api._resolve_block_target_rooms("PROP", room="ALL", room_type="Standar")
		self.assertEqual([r["name"] for r in by_type], ["PROP-101", "PROP-102"])

		with self.assertRaises(_ValidationError):
			self.api._resolve_block_target_rooms("PROP", room="999")

	def test_block_rooms_all_with_conflict_and_idempotency(self):
		self.frappe._fake_clashes["PROP-102"] = "Room is booked (RES-1, Ana, arriving 2026-12-26)"
		res = self.api.block_rooms(
			property="PROP",
			room="ALL",
			from_date="2026-12-26",
			reason="mantenimiento",
			note="Pintura",
		)
		self.assertFalse(res["ok"])
		self.assertEqual(res["total_rooms_targeted"], 3)
		self.assertEqual(res["blocked_count"], 2)
		self.assertEqual(res["already_blocked_count"], 0)
		self.assertEqual(res["skipped_conflicts_count"], 1)
		self.assertEqual(res["from_date"], "2026-12-26")
		self.assertEqual(res["to_date"], "2026-12-27")
		self.assertEqual(res["reason"], "Maintenance")
		self.assertEqual(self.frappe._commits, 1)

		# Re-run: 2 rooms should now be reported as already_blocked, 1 conflict
		res2 = self.api.block_rooms(property="PROP", room="ALL", from_date="2026-12-26")
		self.assertEqual(res2["blocked_count"], 0)
		self.assertEqual(res2["already_blocked_count"], 2)
		self.assertEqual(res2["skipped_conflicts_count"], 1)

	def test_unblock_rooms_all_and_by_name(self):
		self.api.block_rooms(property="PROP", room="ALL", from_date="2026-12-26")
		self.api.block_rooms(property="PROP", room="101", from_date="2027-01-10")
		self.assertEqual(len([b for b in self.frappe._fake_blocks if b["block_status"] == "Active"]), 4)

		rel = self.api.unblock_rooms(property="PROP", room="ALL", from_date="2026-12-26")
		self.assertEqual(rel["released_count"], 3)
		remaining = [b for b in self.frappe._fake_blocks if b["block_status"] == "Active"]
		self.assertEqual(len(remaining), 1)

		rel_one = self.api.unblock_rooms(property="PROP", name=remaining[0]["name"])
		self.assertEqual(rel_one["released_count"], 1)
		self.assertEqual(len([b for b in self.frappe._fake_blocks if b["block_status"] == "Active"]), 0)


if __name__ == "__main__":
	unittest.main()
