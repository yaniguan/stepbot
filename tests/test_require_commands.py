"""A protocol that does nothing must not pass a verifier gate."""
from __future__ import annotations

from stepbot.checker import check_protocol_source

NOOP = 'metadata = {"apiLevel": "2.16"}\n\n\ndef run(protocol):\n    pass\n'
REAL = '''metadata = {"apiLevel": "2.16"}


def run(protocol):
    plate = protocol.load_labware("corning_96_wellplate_360ul_flat", 1)
    res = protocol.load_labware("nest_12_reservoir_15ml", 2)
    tips = protocol.load_labware("opentrons_96_tiprack_300ul", 3)
    p = protocol.load_instrument("p300_single_gen2", "left", tip_racks=[tips])
    liquids = {"water": protocol.define_liquid("water", description="", display_color=None)}
    res["A1"].load_liquid(liquid=liquids["water"], volume=5000)
    p.transfer(50, res["A1"], plate["A1"], new_tip="once")
'''


def test_noop_passes_by_default_for_simulator_parity():
    r = check_protocol_source(NOOP, use_mock=True)
    assert r.ok and r.command_count == 0


def test_noop_fails_when_commands_required():
    r = check_protocol_source(NOOP, use_mock=True, require_commands=True)
    assert not r.ok
    assert any("no liquid-handling" in e for e in r.errors)


def test_real_protocol_still_passes_when_commands_required():
    r = check_protocol_source(REAL, use_mock=True, require_commands=True)
    assert r.ok, r.errors
    assert r.command_count > 0
