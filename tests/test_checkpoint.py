"""solve(checkpoint=...) (r3.11.37): the state after the rungs that changed the found operators,
for generate_pf.py --partial-records (on by default since r3.11.79)."""
from toricpf.driver import solve

TQ = [[-2] + [1 if j // 2 == a else 0 for j in range(8)] for a in range(4)]


def test_checkpoint_states_follow_the_ladder():
    states = []
    I = solve(charges=TQ, mori_rays=TQ, verbose=False, checkpoint=states.append)
    cz = I.setup["cz"]
    assert states, "no checkpoint"
    last = states[-1]
    assert last["route"] == cz["route"] == "filtration"
    assert last["dims"] == {k: tuple(v) for k, v in cz["dims"].items()}
    assert len(last["ops"]) >= len(cz["basis"]) and all(g.order <= 3 for g in last["ops"])
    assert last["charges"] == [[int(x) for x in r] for r in I.setup["charges"]]
    assert last["negative"] == [int(e) for e in I.negative] and last["seeds_needed"] == []
    assert last["ladder"] and last["ladder"][-1]["rung"] == last["rung"] and last["seconds"] > 0


def test_a_failing_checkpoint_does_not_stop_the_solve():
    def boom(state):
        raise OSError("disk full")
    I = solve(charges=TQ, mori_rays=TQ, verbose=False, checkpoint=boom)
    assert I.setup["cz"]["complete"]
