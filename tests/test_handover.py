"""solve(handover=) (draft): a hook asked before a rung's order-2 search while order 2 is short,
and before its order-3 search once order 2 is complete, when nothing is proven and the search has
handover_unknowns or more unknowns.  A dict stops the ladder there, unproven, and becomes
cz["handover"]; anything falsy lets the search go on.  generate_pf.py --handover MODULE:FUNCTION
names a hook."""
import sys
from pathlib import Path

import pytest

from toricpf.driver import solve

OCTIC = [[-4, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 0, -2]]       # h11 = 2: c3 = 1 = h - 1
TQ = [[-2] + [1 if j // 2 == a else 0 for j in range(8)] for a in range(4)]   # c3 = 0


def _order3(state):
    """Stop before the order-3 search (the Fermat routing's hook)."""
    if state["order"] == 3:
        return {"route": "order3", "c3": state["c3"], "fermat": state["c3"] == state["h"] - 1}
    return None


def test_a_hook_stops_a_fermat_type_class_after_order_2():
    I = solve(charges=OCTIC, mori_rays=OCTIC, verbose=False, handover=_order3, handover_unknowns=0)
    cz = I.setup["cz"]
    ho = cz["handover"]
    assert not cz["complete"] and cz["route"] is None
    assert ho["order"] == 3 and ho["route"] == "order3" and ho["c3"] == 1 and ho["fermat"] is True
    assert ho["dims"]["2"][0] == ho["dims"]["2"][1] and ho["dims"]["3"][0] < ho["dims"]["3"][1]
    assert ho["unknowns"] >= 0 and ho["monomials"] >= 1 and ho["before"]
    assert all(g.order == 2 for g in cz["basis"])


def test_the_hook_waits_for_big_searches_and_a_c3_0_class_never_asks_at_order_3():
    I = solve(charges=OCTIC, mori_rays=OCTIC, verbose=False, handover=_order3,
              handover_unknowns=10 ** 9)
    assert I.setup["cz"]["complete"] and I.setup["cz"]["handover"] is None
    I = solve(charges=TQ, mori_rays=TQ, verbose=False, handover=_order3, handover_unknowns=0)
    assert I.setup["cz"]["complete"] and I.setup["cz"]["handover"] is None


def test_an_order_2_hook_sees_the_state_and_can_stop_or_let_go():
    calls, answer = [], {"stop": True}

    def hook(state):
        calls.append(state)
        if state["order"] == 2 and answer["stop"]:
            return {"route": "box", "why": "a test"}
        return None
    I = solve(charges=TQ, mori_rays=TQ, verbose=False, handover=hook, handover_unknowns=1)
    cz = I.setup["cz"]
    assert not cz["complete"] and len(calls) == 1
    s = calls[0]
    assert s["order"] == 2 and s["h"] == 4 and s["c3"] is None and s["rung"] == "Mori degree <= 1"
    assert set(s["dims"]) == {"2", "3"} and s["dims"]["2"][0] < s["dims"]["2"][1]
    assert s["ops"] and all(g.order in (2, 3) for g in s["ops"]) and s["cache"] == {}
    ho = cz["handover"]
    assert ho["before"] == "Mori degree <= 1" and ho["order"] == 2 and ho["route"] == "box"
    assert ho["why"] == "a test" and ho["unknowns"] == s["unknowns"] >= 1
    answer["stop"], calls[:] = False, []
    I = solve(charges=TQ, mori_rays=TQ, verbose=False, handover=hook, handover_unknowns=1)
    assert I.setup["cz"]["complete"] and I.setup["cz"]["handover"] is None and calls
    assert all(c["cache"] is calls[0]["cache"] for c in calls)     # one dict for the solve
    with pytest.raises(ValueError):
        solve(charges=TQ, mori_rays=TQ, verbose=False, handover="box")


def test_the_hook_contract():
    """1.0.0rc1 (Review D, D6.2): state["api"] is the contract's version; a dict stops the ladder
    even when empty; a hook's key does not overwrite the core's facts; the dict must be JSON (it
    becomes the record's field: a set was written as its str); anything but None, False or a
    dict raises."""
    from toricpf.driver import HANDOVER_API
    seen = []

    def hook(ret):
        def f(state):
            seen.append(state["api"])
            return ret if state["order"] == 2 else None
        return f
    ho = solve(charges=TQ, mori_rays=TQ, verbose=False, handover=hook({}),
               handover_unknowns=1).setup["cz"]["handover"]
    assert seen == [HANDOVER_API] == [1] and ho["order"] == 2 and ho["before"]
    ho = solve(charges=TQ, mori_rays=TQ, verbose=False, handover_unknowns=1,
               handover=hook({"order": 99, "dims": "mine", "route": "box", "K": (1, 2)})
               ).setup["cz"]["handover"]
    assert ho["order"] == 2 and ho["dims"]["2"][1] == 6 and ho["route"] == "box"
    assert ho["K"] == [1, 2]                                         # as the record reads it
    with pytest.raises(TypeError, match="not JSON"):
        solve(charges=TQ, mori_rays=TQ, verbose=False, handover=hook({"K": {1, 2}}),
              handover_unknowns=1)
    with pytest.raises(TypeError, match="returned a str"):
        solve(charges=TQ, mori_rays=TQ, verbose=False, handover=hook("box"), handover_unknowns=1)
    I = solve(charges=TQ, mori_rays=TQ, verbose=False, handover=hook(False), handover_unknowns=1)
    assert I.setup["cz"]["complete"] and I.setup["cz"]["handover"] is None


def test_generate_pf_names_the_hook():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import generate_pf as gp
    import json
    assert gp.handover_hook("json:dumps") is json.dumps
    for bad in ("json", "json:", ":dumps", "json:no_such_function", "json:__doc__"):
        with pytest.raises((ValueError, AttributeError)):
            gp.handover_hook(bad)
