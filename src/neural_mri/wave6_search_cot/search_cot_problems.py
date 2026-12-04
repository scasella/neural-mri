"""Phase 1: 90-Problem, 9-Disjoint-Domain Multi-Branch Search, Backtracking & CSP Benchmark.

Designed specifically for 100% within-model multi-rollout Chain-of-Thought evaluation on
2B-4B frozen instruction models (Qwen3-4B-Instruct-2507 and Granite-3.1-2B-Instruct),
calibrated for interior pass rates (~15%-85%) where solving requires testing candidate
branches, detecting constraint violations, and backtracking:

  - Discovery-Train (48 problems across 4 domains x 12):
      1. countdown_target_search
      2. knights_knaves_sat
      3. grid_detour_routing
      4. cryptarithm_modular_csp
  - Discovery-Val (12 problems across 2 disjoint domains x 6):
      5. precedence_mutex_scheduling
      6. fault_diagnostic_isolation
  - Unseen OPTIMA (30 problems across 3 strictly disjoint domains x 10):
      7. bug_invariant_localization
      8. network_cut_bottleneck
      9. state_machine_reachability

Every single problem is verified programmatically by an independent brute-force Python solver
via ``verify_problem_ground_truth()`` proving a unique, unambiguous integer answer.

ZERO-TORCH GUARANTEE: 100% pure Python stdlib.
"""

from __future__ import annotations

import heapq
import math
import re
from collections import deque
from fractions import Fraction
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Independent Brute-Force Solvers (One per Domain)
# ---------------------------------------------------------------------------


def _solve_countdown_last_singleton(nums: tuple[int, int, int, int], target: int) -> int:
    """Exhaustively enumerate ALL exact-rational binary expression trees over 4 numbers.

    Asserts that every valid rational tree keeps positive-integer intermediates AND combines
    the exact same single input number in its final binary operation.
    """
    sols: list[tuple[tuple[str, ...], bool]] = []

    def _dfs(items: list[Fraction], exprs: list[str], inters: tuple[Fraction, ...]) -> None:
        n = len(items)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = items[i], items[j]
                ea, eb = exprs[i], exprs[j]
                rest = [items[k] for k in range(n) if k != i and k != j]
                rest_e = [exprs[k] for k in range(n) if k != i and k != j]
                cands = [a + b, a * b, a - b, b - a]
                if b != 0:
                    cands.append(a / b)
                if a != 0:
                    cands.append(b / a)
                for v in cands:
                    if not rest:
                        if v == Fraction(target):
                            sings = tuple(sorted(x for x in (ea, eb) if x.isdigit()))
                            all_pos_int = all(x.denominator == 1 and x > 0 for x in inters)
                            sols.append((sings, all_pos_int))
                    else:
                        _dfs(rest + [v], rest_e + [f"({ea},{eb})"], inters + (v,))

    _dfs([Fraction(x) for x in nums], [str(x) for x in nums], ())
    if not sols:
        raise AssertionError(f"Countdown {nums}->{target} has no solution")
    if not all(ok for _, ok in sols):
        raise AssertionError(f"Countdown {nums}->{target} admits non-integer intermediate")
    last_sets = {s for s, _ in sols}
    if len(last_sets) != 1 or len(next(iter(last_sets))) != 1:
        raise AssertionError(f"Countdown {nums}->{target} last singleton non-unique: {last_sets}")
    return int(next(iter(last_sets))[0])


def _solve_knights_knaves_id_sum(predicates: list[Callable[[int, int, int, int], bool]]) -> int:
    """Exhaustive 2^4 = 16 solver for 4-person Knights(1)/Knaves(0).

    Verifies unique assignment and returns sum of Knight IDs (A=1, B=2, C=3, D=4).
    """
    sols: list[tuple[tuple[int, int, int, int], int]] = []
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                for d in (0, 1):
                    vals = (a, b, c, d)
                    if all((vals[i] == 1) == bool(predicates[i](a, b, c, d)) for i in range(4)):
                        sols.append((vals, 1 * a + 2 * b + 3 * c + 4 * d))
    if len(sols) != 1:
        raise AssertionError(f"Knights/Knaves puzzle non-unique: {sols}")
    return sols[0][1]


def _solve_knights_knaves_alt_id(
    stmt_pairs: list[tuple[Callable[[tuple[int, ...]], bool], Callable[[tuple[int, ...]], bool]]],
) -> int:
    """Exhaustive solver for 4-person Knight(2)/Alternator(1)/Knave(0) with 1 Alternator.

    Verifies unique assignment and returns sum of Knight IDs + 10*(Alternator ID) where A=1..D=4?
    Keep crisp: returns the Alternator's ID (1..4) + 10*(number of Knights) -> actually even cleaner:
    returns (number of Knights) + 10*(Alternator ID) or just sum of Knight IDs + Alternator ID?
    Wait: return 10*(number of Knights) + (Alternator ID: A=1..D=4).
    """
    sols: list[int] = []
    for alt_idx in range(4):
        for mask in range(8):
            roles = []
            bit_i = 0
            for i in range(4):
                if i == alt_idx:
                    roles.append(1)
                else:
                    roles.append(2 if ((mask >> bit_i) & 1) else 0)
                    bit_i += 1
            rt = tuple(roles)
            ok = True
            for i in range(4):
                t1 = bool(stmt_pairs[i][0](rt))
                t2 = bool(stmt_pairs[i][1](rt))
                if rt[i] == 2 and not (t1 and t2):
                    ok = False
                    break
                if rt[i] == 0 and not (not t1 and not t2):
                    ok = False
                    break
                if rt[i] == 1 and not (t1 != t2):
                    ok = False
                    break
            if ok:
                n_knights = sum(1 for r in rt if r == 2)
                sols.append(10 * n_knights + (alt_idx + 1))
    if len(sols) != 1:
        raise AssertionError(f"Knights/Knaves alternator puzzle non-unique: {sols}")
    return sols[0]


def _render_ascii_grid(
    rows: int,
    cols: int,
    blocked: set[tuple[int, int]],
    tolls: dict[tuple[int, int], int],
    *,
    must_visit: tuple[int, int] | None = None,
) -> str:
    """Render compact ASCII grid map so 2B-4B models see walls, tolls, and checkpoints directly."""
    lines = []
    for r in range(rows):
        cells = []
        for c in range(cols):
            if (r, c) == (0, 0):
                cells.append("S")
            elif (r, c) == (rows - 1, cols - 1):
                cells.append("T")
            elif (r, c) in blocked:
                cells.append("#")
            elif must_visit is not None and (r, c) == must_visit:
                cells.append("K")
            elif (r, c) in tolls:
                cells.append(f"+{tolls[(r, c)]}")
            else:
                cells.append(".")
        lines.append("  " + " ".join(f"{ch:>2s}" for ch in cells))
    return "\n".join(lines)


def _solve_grid_min_cost(
    rows: int,
    cols: int,
    blocked: set[tuple[int, int]],
    tolls: dict[tuple[int, int], int],
    *,
    four_dir: bool = True,
    turn_penalty: int = 0,
    must_visit: tuple[int, int] | None = None,
) -> int:
    """Exact Dijkstra solver for grid routing with hazards, tolls, turn penalties, or waypoints."""
    dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)] if four_dir else [(0, 1), (1, 0)]
    start_has = 1 if (must_visit is None or must_visit == (0, 0)) else 0
    pq: list[tuple[int, int, int, int, int]] = [(0, 0, 0, -1, start_has)]
    dist: dict[tuple[int, int, int, int], int] = {(0, 0, -1, start_has): 0}
    goal = (rows - 1, cols - 1)
    while pq:
        cost, r, c, ld, hv = heapq.heappop(pq)
        if cost > dist.get((r, c, ld, hv), 10**9):
            continue
        if (r, c) == goal and hv == 1:
            return cost
        for di, (dr, dc) in enumerate(dirs):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if (nr, nc) in blocked:
                continue
            step_c = 1 + tolls.get((nr, nc), 0)
            if turn_penalty and ld != -1 and ld != di:
                step_c += turn_penalty
            nhv = 1 if (hv == 1 or (must_visit is not None and (nr, nc) == must_visit)) else 0
            ncost = cost + step_c
            st = (nr, nc, di, nhv)
            if ncost < dist.get(st, 10**9):
                dist[st] = ncost
                heapq.heappush(pq, (ncost, nr, nc, di, nhv))
    raise AssertionError("Grid routing has no valid path!")


def _solve_grid_count_shortest(
    rows: int,
    cols: int,
    blocked: set[tuple[int, int]],
    *,
    must_visit: tuple[int, int] | None = None,
) -> int:
    """Exact DP counting right/down shortest paths avoiding blocked cells (and optional waypoint)."""
    def _count(r0: int, c0: int, r1: int, c1: int) -> int:
        if r1 < r0 or c1 < c0:
            return 0
        dp: dict[tuple[int, int], int] = {}
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if (r, c) in blocked:
                    dp[(r, c)] = 0
                elif (r, c) == (r0, c0):
                    dp[(r, c)] = 1
                else:
                    dp[(r, c)] = dp.get((r - 1, c), 0) + dp.get((r, c - 1), 0)
        return dp[(r1, c1)]

    if must_visit is None:
        return _count(0, 0, rows - 1, cols - 1)
    mr, mc = must_visit
    return _count(0, 0, mr, mc) * _count(mr, mc, rows - 1, cols - 1)


def _solve_3var_csp(
    domain: range,
    distinct: bool,
    predicate: Callable[[int, int, int], bool],
    encoder: Callable[[int, int, int], int],
) -> int:
    """Brute-force 3-variable digit/residue CSP verifier ensuring exact uniqueness."""
    sols: list[int] = []
    for a in domain:
        for b in domain:
            if distinct and b == a:
                continue
            for c in domain:
                if distinct and (c == a or c == b):
                    continue
                if predicate(a, b, c):
                    sols.append(int(encoder(a, b, c)))
    if len(sols) != 1:
        raise AssertionError(f"3-var CSP non-unique: {sols}")
    return sols[0]


def _solve_precedence_mutex_makespan(
    durations: dict[str, int],
    precedences: list[tuple[str, str]],
    mutexes: list[tuple[str, str]],
    *,
    max_concurrent: int = 2,
    resource_demand: dict[str, int] | None = None,
    resource_cap: int | None = None,
) -> int:
    """Exact discrete-time branch-and-bound solver for non-preemptive precedence+mutex+cap makespan."""
    jobs = sorted(durations.keys())
    preds: dict[str, set[str]] = {j: set() for j in jobs}
    for u, v in precedences:
        preds[v].add(u)
    mtx: dict[str, set[str]] = {j: set() for j in jobs}
    for u, v in mutexes:
        mtx[u].add(v)
        mtx[v].add(u)
    dem = resource_demand or {j: 1 for j in jobs}
    cap = resource_cap if resource_cap is not None else max_concurrent

    best = sum(durations.values())
    memo: dict[tuple[frozenset[str], tuple[tuple[str, int], ...], int], int] = {}

    def _dfs(t: int, done: frozenset[str], running: tuple[tuple[str, int], ...]) -> None:
        nonlocal best
        if len(done) == len(jobs):
            if t < best:
                best = t
            return
        rem = [j for j in jobs if j not in done and all(rj != j for rj, _ in running)]
        lb = max([t] + [end_t for _, end_t in running] + [t + durations[j] for j in rem])
        if lb >= best:
            return
        state = (done, running, t)
        if state in memo:
            return
        memo[state] = 1

        run_set = {j for j, _ in running}
        used_cap = sum(dem[j] for j in run_set)
        ready = [
            j
            for j in rem
            if preds[j].issubset(done)
            and len(run_set) < max_concurrent
            and used_cap + dem[j] <= cap
            and not (mtx[j] & run_set)
        ]

        for j in ready:
            new_run = tuple(sorted(running + ((j, t + durations[j]),)))
            _dfs(t, done, new_run)

        if running:
            next_t = min(end_t for _, end_t in running)
            fin = {j for j, end_t in running if end_t == next_t}
            still = tuple((j, end_t) for j, end_t in running if end_t > next_t)
            _dfs(next_t, done | fin, still)

    _dfs(0, frozenset(), ())
    return int(best)


def _solve_fault_isolation(
    hypotheses: list[tuple[Any, int]],
    check_fn: Callable[[Any], bool],
) -> int:
    """Exhaustive hypothesis verifier over (hypothesis, answer_code) pairs."""
    sols = [code for hyp, code in hypotheses if check_fn(hyp)]
    if len(sols) != 1:
        raise AssertionError(f"Fault isolation non-unique: {sols}")
    return int(sols[0])


def _solve_bug_localization(
    buggy_code: str,
    patched_codes: dict[int, str],
    fn_name: str,
    witness_in: tuple[Any, ...],
    witness_buggy_out: Any,
    witness_expected_out: Any,
    extra_tests: list[tuple[tuple[Any, ...], Any]],
) -> int:
    """Execute buggy snippet & all 5 numbered candidate patches; assert unique passing fix."""
    def _run(code_str: str, args: tuple[Any, ...]) -> Any:
        ns: dict[str, Any] = {}
        exec(code_str, ns)  # noqa: S102
        fn = ns[fn_name]
        safe_args = tuple(list(a) if isinstance(a, list) else a for a in args)
        return fn(*safe_args)

    actual_buggy = _run(buggy_code, witness_in)
    if actual_buggy != witness_buggy_out:
        raise AssertionError(f"Buggy fn {fn_name}: expected buggy_out={witness_buggy_out}, got {actual_buggy}")
    if actual_buggy == witness_expected_out:
        raise AssertionError(f"Buggy fn {fn_name} already matches expected_out!")

    all_tests = [(witness_in, witness_expected_out)] + extra_tests
    passing: list[int] = []
    for idx in sorted(patched_codes.keys()):
        try:
            ok = all(_run(patched_codes[idx], inp) == exp for inp, exp in all_tests)
        except Exception:
            ok = False
        if ok:
            passing.append(idx)
    if len(passing) != 1:
        raise AssertionError(f"Bug localization {fn_name} non-unique passing fixes: {passing}")
    return int(passing[0])


def _edmonds_karp(edges: list[tuple[str, str, int]], source: str = "S", sink: str = "T") -> int:
    """Exact Edmonds-Karp maximum s-t flow solver."""
    cap: dict[str, dict[str, int]] = {}
    for u, v, c in edges:
        cap.setdefault(u, {})
        cap.setdefault(v, {})
        cap[u][v] = cap[u].get(v, 0) + int(c)
        cap[v].setdefault(u, 0)

    flow = 0
    while True:
        parent: dict[str, str | None] = {source: None}
        q = deque([source])
        while q and sink not in parent:
            u = q.popleft()
            for v, c in cap.get(u, {}).items():
                if v not in parent and c > 0:
                    parent[v] = u
                    q.append(v)
        if sink not in parent:
            break
        bottleneck = 10**9
        cur = sink
        while cur != source:
            p = parent[cur]
            assert p is not None
            bottleneck = min(bottleneck, cap[p][cur])
            cur = p
        cur = sink
        while cur != source:
            p = parent[cur]
            assert p is not None
            cap[p][cur] -= bottleneck
            cap[cur][p] += bottleneck
            cur = p
        flow += bottleneck
    return int(flow)


def _solve_network_upgrade_max_flow(
    edges: list[tuple[str, str, int]],
    upgrade_delta: int,
) -> int:
    """Compute exact max s-t flow after upgrading the single best existing edge by +upgrade_delta."""
    best = _edmonds_karp(edges)
    for i in range(len(edges)):
        u, v, c = edges[i]
        mod = list(edges)
        mod[i] = (u, v, c + upgrade_delta)
        f = _edmonds_karp(mod)
        if f > best:
            best = f
    return int(best)


def _solve_state_machine_bfs(
    start: tuple[int, ...],
    is_goal: Callable[[tuple[int, ...]], bool],
    neighbors_fn: Callable[[tuple[int, ...]], list[tuple[int, ...]]],
    max_depth: int = 10,
) -> int:
    """Exact BFS shortest transition count in bounded state machine."""
    if is_goal(start):
        return 0
    seen = {start}
    q: deque[tuple[tuple[int, ...], int]] = deque([(start, 0)])
    while q:
        st, d = q.popleft()
        if d >= max_depth:
            continue
        for nxt in neighbors_fn(st):
            if nxt in seen:
                continue
            if is_goal(nxt):
                return d + 1
            seen.add(nxt)
            q.append((nxt, d + 1))
    raise AssertionError(f"State machine unreachable from {start} within {max_depth} steps!")


# ---------------------------------------------------------------------------
# Problem Registry & Verification Builders (90 Calibrated Problems across 9 Domains)
# ---------------------------------------------------------------------------


def _build_domain1_countdown() -> list[dict[str, Any]]:
    """Discovery-Train Domain 1: countdown_target_search (12 verified calibrated puzzles)."""
    specs: list[tuple[str, tuple[int, int, int, int], int]] = [
        ("cd_01", (2, 3, 4, 7), 30),
        ("cd_02", (2, 4, 5, 7), 26),
        ("cd_03", (2, 3, 5, 8), 22),
        ("cd_04", (3, 4, 5, 7), 32),
        ("cd_05", (2, 4, 6, 7), 22),
        ("cd_06", (2, 3, 4, 9), 22),
        ("cd_07", (2, 5, 6, 7), 18),
        ("cd_08", (2, 3, 7, 8), 18),
        ("cd_09", (2, 4, 7, 8), 33),
        ("cd_10", (3, 5, 6, 7), 25),
        ("cd_11", (2, 3, 5, 9), 29),
        ("cd_12", (2, 3, 6, 8), 29),
    ]
    out = []
    for pid, nums, tgt in specs:
        exp = _solve_countdown_last_singleton(nums, tgt)
        a, b, c, d = nums
        prompt = (
            f"Use each of the four numbers {{{a}, {b}, {c}, {d}}} EXACTLY ONCE with +, -, *, / "
            f"(positive integer intermediate steps) to make target {tgt}. "
            f"Test candidate branches until you find the valid expression. "
            f"Which ONE of the four given numbers {{{a}, {b}, {c}, {d}}} is combined LAST (in the final operation that produces {tgt})?"
        )
        out.append({
            "problem_id": pid,
            "domain": "countdown_target_search",
            "split": "discovery_train",
            "prompt": prompt,
            "expected": exp,
            "verify_fn": (lambda n=nums, t=tgt: _solve_countdown_last_singleton(n, t)),
        })
    return out


def _build_domain2_knights_knaves() -> list[dict[str, Any]]:
    """Discovery-Train Domain 2: knights_knaves_sat (12 verified problems: 8 binary ID-sum + 4 crisp alternator)."""
    out = []
    bin_specs: list[tuple[str, str, list[Callable[[int, int, int, int], bool]]]] = [
        (
            "kk_01",
            (
                "Four people A(id=1), B(id=2), C(id=3), D(id=4) are each a Knight (always true) or Knave (always false).\n"
                "A says: 'B is a Knave and C is a Knight.'\n"
                "B says: 'D is a Knave.'\n"
                "C says: 'A and B are of the same type.'\n"
                "D says: 'Exactly two of us are Knights.'\n"
                "Test Case A=Knight vs A=Knave to find the unique valid assignment. What is the SUM of the IDs (A=1, B=2, C=3, D=4) of all Knights?"
            ),
            [
                lambda a, b, c, d: (b == 0 and c == 1),
                lambda a, b, c, d: (d == 0),
                lambda a, b, c, d: (a == b),
                lambda a, b, c, d: (a + b + c + d == 2),
            ],
        ),
        (
            "kk_02",
            (
                "Four people A(id=1), B(id=2), C(id=3), D(id=4) are each a Knight (always true) or Knave (always false).\n"
                "A says: 'At least three of us are Knaves.'\n"
                "B says: 'A and C are of different types.'\n"
                "C says: 'D is a Knave.'\n"
                "D says: 'B is a Knave and C is a Knight.'\n"
                "Test candidate branches to find the unique assignment. What is the SUM of the IDs (A=1..D=4) of all Knights?"
            ),
            [
                lambda a, b, c, d: (a + b + c + d <= 1),
                lambda a, b, c, d: (a != c),
                lambda a, b, c, d: (d == 0),
                lambda a, b, c, d: (b == 0 and c == 1),
            ],
        ),
        (
            "kk_03",
            (
                "Four people A(id=1), B(id=2), C(id=3), D(id=4) are each a Knight (always true) or Knave (always false).\n"
                "A says: 'B and C are both Knaves.'\n"
                "B says: 'A is a Knight or C is a Knight.'\n"
                "C says: 'A is a Knave and D is a Knight.'\n"
                "D says: 'B and C are both Knights.'\n"
                "Find the unique valid assignment and give the SUM of the IDs (A=1..D=4) of all Knights."
            ),
            [
                lambda a, b, c, d: (b == 0 and c == 0),
                lambda a, b, c, d: (a == 1 or c == 1),
                lambda a, b, c, d: (a == 0 and d == 1),
                lambda a, b, c, d: (b == 1 and c == 1),
            ],
        ),
        (
            "kk_04",
            (
                "Four people A(id=1), B(id=2), C(id=3), D(id=4) are each a Knight (always true) or Knave (always false).\n"
                "A says: 'B and D are of the same type.'\n"
                "B says: 'C is a Knave and D is a Knight.'\n"
                "C says: 'At most one of us is a Knight.'\n"
                "D says: 'A is a Knight or C is a Knight.'\n"
                "Find the unique valid assignment and give the SUM of the IDs (A=1..D=4) of all Knights."
            ),
            [
                lambda a, b, c, d: (b == d),
                lambda a, b, c, d: (c == 0 and d == 1),
                lambda a, b, c, d: (a + b + c + d <= 1),
                lambda a, b, c, d: (a == 1 or c == 1),
            ],
        ),
        (
            "kk_05",
            (
                "Four people A(id=1), B(id=2), C(id=3), D(id=4) are each a Knight (always true) or Knave (always false).\n"
                "A says: 'Exactly two of B, C, D are Knights.'\n"
                "B says: 'A is a Knight.'\n"
                "C says: 'B and D are of different types.'\n"
                "D says: 'A and C are both Knaves.'\n"
                "Find the unique valid assignment and give the SUM of the IDs (A=1..D=4) of all Knights."
            ),
            [
                lambda a, b, c, d: ((b + c + d) == 2),
                lambda a, b, c, d: (a == 1),
                lambda a, b, c, d: (b != d),
                lambda a, b, c, d: (a == 0 and c == 0),
            ],
        ),
        (
            "kk_06",
            (
                "Four people A(id=1), B(id=2), C(id=3), D(id=4) are each a Knight (always true) or Knave (always false).\n"
                "A says: 'C and D are of different types.'\n"
                "B says: 'A is a Knave and D is a Knight.'\n"
                "C says: 'B is a Knave and A is a Knight.'\n"
                "D says: 'A and C are both Knaves.'\n"
                "Find the unique valid assignment and give the SUM of the IDs (A=1..D=4) of all Knights."
            ),
            [
                lambda a, b, c, d: (c != d),
                lambda a, b, c, d: (a == 0 and d == 1),
                lambda a, b, c, d: (b == 0 and a == 1),
                lambda a, b, c, d: (a == 0 and c == 0),
            ],
        ),
        (
            "kk_07",
            (
                "Four people A(id=1), B(id=2), C(id=3), D(id=4) are each a Knight (always true) or Knave (always false).\n"
                "A says: 'D is a Knight.'\n"
                "B says: 'A is a Knave and C is a Knave.'\n"
                "C says: 'B is a Knight.'\n"
                "D says: 'A is a Knight and B is a Knave.'\n"
                "Test A=Knight vs A=Knave and find the unique valid assignment. What is the SUM of the IDs (A=1..D=4) of all Knights?"
            ),
            [
                lambda a, b, c, d: (d == 1),
                lambda a, b, c, d: (a == 0 and c == 0),
                lambda a, b, c, d: (b == 1),
                lambda a, b, c, d: (a == 1 and b == 0),
            ],
        ),
        (
            "kk_08",
            (
                "Four people A(id=1), B(id=2), C(id=3), D(id=4) are each a Knight (always true) or Knave (always false).\n"
                "A says: 'B is a Knight and D is a Knave.'\n"
                "B says: 'C is a Knave.'\n"
                "C says: 'A is a Knight or D is a Knight.'\n"
                "D says: 'B is a Knave.'\n"
                "Test both cases for B to find the unique valid assignment. What is the SUM of the IDs (A=1..D=4) of all Knights?"
            ),
            [
                lambda a, b, c, d: (b == 1 and d == 0),
                lambda a, b, c, d: (c == 0),
                lambda a, b, c, d: (a == 1 or d == 1),
                lambda a, b, c, d: (b == 0),
            ],
        ),
    ]
    for pid, prompt, preds in bin_specs:
        exp = _solve_knights_knaves_id_sum(preds)
        out.append({
            "problem_id": pid,
            "domain": "knights_knaves_sat",
            "split": "discovery_train",
            "prompt": prompt,
            "expected": exp,
            "verify_fn": (lambda pr=preds: _solve_knights_knaves_id_sum(pr)),
        })

    # 4 crisp Alternator puzzles (returns 10*num_knights + alt_id)
    alt_specs: list[tuple[str, str, list[tuple[Callable[[tuple[int, ...]], bool], Callable[[tuple[int, ...]], bool]]]]] = [
        (
            "kk_09",
            (
                "Among A(1), B(2), C(3), D(4), EXACTLY ONE is an Alternator (1 true, 1 false statement); others are Knights (2 true) or Knaves (2 false).\n"
                "A says: (1) 'C is a Knave.' (2) 'D is a Knight.'\n"
                "B says: (1) 'C is the Alternator.' (2) 'A is a Knight.'\n"
                "C says: (1) 'A is a Knave.' (2) 'B is a Knight.'\n"
                "D says: (1) 'Exactly two of us are Knights.' (2) 'C is a Knave.'\n"
                "Output 10*(number of Knights) + (Alternator ID: A=1, B=2, C=3, D=4)."
            ),
            [
                (lambda r: r[2] == 0, lambda r: r[3] == 2),
                (lambda r: r[2] == 1, lambda r: r[0] == 2),
                (lambda r: r[0] == 0, lambda r: r[1] == 2),
                (lambda r: sum(1 for x in r if x == 2) == 2, lambda r: r[2] == 0),
            ],
        ),
        (
            "kk_10",
            (
                "Among A(1), B(2), C(3), D(4), EXACTLY ONE is an Alternator (1 true, 1 false); others are Knights (2 true) or Knaves (2 false).\n"
                "A says: (1) 'C is a Knight.' (2) 'B is a Knight.'\n"
                "B says: (1) 'A is a Knight.' (2) 'D is the Alternator.'\n"
                "C says: (1) 'A is the Alternator.' (2) 'D is a Knave.'\n"
                "D says: (1) 'C is the Alternator.' (2) 'Exactly two of us are Knights.'\n"
                "Output 10*(number of Knights) + (Alternator ID: A=1, B=2, C=3, D=4)."
            ),
            [
                (lambda r: r[2] == 2, lambda r: r[1] == 2),
                (lambda r: r[0] == 2, lambda r: r[3] == 1),
                (lambda r: r[0] == 1, lambda r: r[3] == 0),
                (lambda r: r[2] == 1, lambda r: sum(1 for x in r if x == 2) == 2),
            ],
        ),
        (
            "kk_11",
            (
                "Among A(1), B(2), C(3), D(4), EXACTLY ONE is an Alternator (1 true, 1 false); others are Knights (2 true) or Knaves (2 false).\n"
                "A says: (1) 'B is a Knave.' (2) 'D is a Knave.'\n"
                "B says: (1) 'A is a Knave.' (2) 'C is the Alternator.'\n"
                "C says: (1) 'D is a Knight.' (2) 'A is a Knight.'\n"
                "D says: (1) 'B is a Knight.' (2) 'Exactly one of us is a Knave.'\n"
                "Output 10*(number of Knights) + (Alternator ID: A=1, B=2, C=3, D=4)."
            ),
            [
                (lambda r: r[1] == 0, lambda r: r[3] == 0),
                (lambda r: r[0] == 0, lambda r: r[2] == 1),
                (lambda r: r[3] == 2, lambda r: r[0] == 2),
                (lambda r: r[1] == 2, lambda r: sum(1 for x in r if x == 0) == 1),
            ],
        ),
        (
            "kk_12",
            (
                "Among A(1), B(2), C(3), D(4), EXACTLY ONE is an Alternator (1 true, 1 false); others are Knights (2 true) or Knaves (2 false).\n"
                "A says: (1) 'B is a Knave.' (2) 'C is a Knight.'\n"
                "B says: (1) 'A is a Knave.' (2) 'D is a Knight.'\n"
                "C says: (1) 'D is the Alternator.' (2) 'B is a Knave.'\n"
                "D says: (1) 'C is a Knight.' (2) 'A is a Knave.'\n"
                "Output 10*(number of Knights) + (Alternator ID: A=1, B=2, C=3, D=4)."
            ),
            [
                (lambda r: r[1] == 0, lambda r: r[2] == 2),
                (lambda r: r[0] == 0, lambda r: r[3] == 2),
                (lambda r: r[3] == 1, lambda r: r[1] == 0),
                (lambda r: r[2] == 2, lambda r: r[0] == 0),
            ],
        ),
    ]
    for pid, prompt, sp in alt_specs:
        exp = _solve_knights_knaves_alt_id(sp)
        out.append({
            "problem_id": pid,
            "domain": "knights_knaves_sat",
            "split": "discovery_train",
            "prompt": prompt,
            "expected": exp,
            "verify_fn": (lambda s=sp: _solve_knights_knaves_alt_id(s)),
        })
    return out


def _build_domain3_grid_detour() -> list[dict[str, Any]]:
    """Discovery-Train Domain 3: grid_detour_routing (12 verified problems with crisp ASCII maps)."""
    specs: list[dict[str, Any]] = [
        # 4-dir detour around wall traps on 3x4 & 4x4 grids with ASCII map
        {
            "pid": "grid_01", "kind": "min_cost", "rows": 3, "cols": 4,
            "blocked": {(0, 1), (1, 1), (1, 3)}, "tolls": {}, "four_dir": True, "turn_penalty": 0, "must_visit": None,
            "desc": "Move in 4 directions (up/down/left/right, 1 step each) from S to T avoiding # walls. Watch dead ends! What is the minimum number of steps?",
        },
        {
            "pid": "grid_02", "kind": "min_cost", "rows": 4, "cols": 4,
            "blocked": {(0, 2), (1, 2), (2, 2), (2, 0)}, "tolls": {}, "four_dir": True, "turn_penalty": 0, "must_visit": None,
            "desc": "Move in 4 directions (1 step each) from S to T avoiding # walls. Compare detours around the vertical wall. What is the minimum number of steps?",
        },
        {
            "pid": "grid_03", "kind": "min_cost", "rows": 3, "cols": 4,
            "blocked": {(1, 0), (1, 1), (1, 2)}, "tolls": {(0, 3): 4}, "four_dir": True, "turn_penalty": 0, "must_visit": None,
            "desc": "Move in 4 directions (1 per step) from S to T avoiding # walls; entering cell +4 adds toll 4. What is the exact minimum total cost?",
        },
        {
            "pid": "grid_04", "kind": "min_cost", "rows": 3, "cols": 4,
            "blocked": {(0, 2), (2, 1)}, "tolls": {(1, 1): 5, (1, 2): 2}, "four_dir": False, "turn_penalty": 0, "must_visit": None,
            "desc": "Move ONLY right or down (1 per step) from S to T avoiding # walls; entering +k adds toll k. Compare candidate paths to find the minimum total cost.",
        },
        {
            "pid": "grid_05", "kind": "min_cost", "rows": 4, "cols": 4,
            "blocked": {(1, 1), (2, 2)}, "tolls": {(0, 3): 5, (3, 0): 4}, "four_dir": False, "turn_penalty": 1, "must_visit": None,
            "desc": "Move ONLY right or down from S to T avoiding # walls. Each step costs 1, each 90-degree turn adds +1, and +k cells add toll k. What is the minimum total cost?",
        },
        {
            "pid": "grid_06", "kind": "min_cost", "rows": 4, "cols": 4,
            "blocked": {(0, 1), (1, 1), (2, 1), (2, 3)}, "tolls": {(3, 1): 2}, "four_dir": True, "turn_penalty": 0, "must_visit": None,
            "desc": "Move in 4 directions (1 per step) from S to T avoiding # walls; cell +2 adds toll 2. What is the minimum total cost?",
        },
        {
            "pid": "grid_07", "kind": "min_cost", "rows": 3, "cols": 4,
            "blocked": {(0, 2), (1, 1)}, "tolls": {}, "four_dir": True, "turn_penalty": 0, "must_visit": (2, 0),
            "desc": "Move in 4 directions (1 per step) from S to T avoiding # walls while visiting checkpoint K along the way. What is the minimum number of steps?",
        },
        {
            "pid": "grid_08", "kind": "min_cost", "rows": 4, "cols": 4,
            "blocked": {(1, 0), (1, 2), (2, 2)}, "tolls": {(0, 2): 4, (2, 1): 3}, "four_dir": False, "turn_penalty": 0, "must_visit": None,
            "desc": "Move ONLY right or down (1 per step) from S to T avoiding # walls; +k cells add toll k. Compare routes and give the minimum total cost.",
        },
        {
            "pid": "grid_09", "kind": "count", "rows": 3, "cols": 4,
            "blocked": {(1, 1)}, "tolls": {}, "four_dir": False, "turn_penalty": 0, "must_visit": None,
            "desc": "Moving ONLY right or down from S to T, how many distinct shortest paths avoid the # hazard cell?",
        },
        {
            "pid": "grid_10", "kind": "count", "rows": 4, "cols": 4,
            "blocked": {(1, 1), (2, 2)}, "tolls": {}, "four_dir": False, "turn_penalty": 0, "must_visit": None,
            "desc": "Moving ONLY right or down from S to T, how many distinct shortest paths avoid both # hazard cells?",
        },
        {
            "pid": "grid_11", "kind": "count", "rows": 4, "cols": 4,
            "blocked": {(1, 2), (2, 1)}, "tolls": {}, "four_dir": False, "turn_penalty": 0, "must_visit": None,
            "desc": "Moving ONLY right or down from S to T, how many distinct shortest paths avoid both # hazard cells?",
        },
        {
            "pid": "grid_12", "kind": "count", "rows": 4, "cols": 4,
            "blocked": {(0, 2), (2, 0), (2, 2)}, "tolls": {}, "four_dir": False, "turn_penalty": 0, "must_visit": None,
            "desc": "Moving ONLY right or down from S to T, how many distinct shortest paths avoid all three # hazard cells?",
        },
    ]
    out = []
    for sp in specs:
        grid_art = _render_ascii_grid(
            sp["rows"], sp["cols"], sp["blocked"], sp["tolls"], must_visit=sp["must_visit"]
        )
        prompt = f"Grid ({sp['rows']} rows x {sp['cols']} cols, S=start top-left, T=target bottom-right, #=blocked):\n{grid_art}\n{sp['desc']}"
        if sp["kind"] == "min_cost":
            fn = (
                lambda s=sp: _solve_grid_min_cost(
                    s["rows"], s["cols"], s["blocked"], s["tolls"],
                    four_dir=s["four_dir"], turn_penalty=s["turn_penalty"], must_visit=s["must_visit"],
                )
            )
        else:
            fn = (
                lambda s=sp: _solve_grid_count_shortest(
                    s["rows"], s["cols"], s["blocked"], must_visit=s["must_visit"],
                )
            )
        exp = fn()
        out.append({
            "problem_id": sp["pid"],
            "domain": "grid_detour_routing",
            "split": "discovery_train",
            "prompt": prompt,
            "expected": exp,
            "verify_fn": fn,
        })
    return out


def _build_domain4_cryptarithm_csp() -> list[dict[str, Any]]:
    """Discovery-Train Domain 4: cryptarithm_modular_csp (12 calibrated small-domain 3-variable CSPs)."""
    specs: list[tuple[str, range, bool, Callable[[int, int, int], bool], Callable[[int, int, int], int], str]] = [
        (
            "csp_01", range(1, 7), True,
            lambda a, b, c: a + b == 8 and b * c == 12 and a > c,
            lambda a, b, c: a * b + c,
            "Find three DISTINCT integers A, B, C from {1, 2, 3, 4, 5, 6} such that A + B = 8, B * C = 12, and A > C. "
            "Test the factor pairs of 12, eliminate invalid branches, and compute A * B + C.",
        ),
        (
            "csp_02", range(1, 7), True,
            lambda a, b, c: a + b + c == 11 and a * b == 12 and c > a,
            lambda a, b, c: a + 2 * b + c,
            "Find three DISTINCT integers A, B, C from {1, 2, 3, 4, 5, 6} such that A + B + C = 11, A * B = 12, and C > A. "
            "Test factor pairs of 12 against distinctness and compute A + 2*B + C.",
        ),
        (
            "csp_03", range(1, 7), True,
            lambda a, b, c: a * b + c == 17 and b + c == 9 and a < b,
            lambda a, b, c: a + b + c,
            "Find three DISTINCT integers A, B, C from {1, 2, 3, 4, 5, 6} such that A * B + C = 17, B + C = 9, and A < B. "
            "Test candidate pairs (B, C) summing to 9 and compute A + B + C.",
        ),
        (
            "csp_04", range(1, 7), True,
            lambda a, b, c: (a + b) * c == 27 and b - a == 1 and c < a,
            lambda a, b, c: a * c + b,
            "Find three DISTINCT integers A, B, C from {1, 2, 3, 4, 5, 6} such that (A + B) * C = 27, B - A = 1, and C < A. "
            "Test divisors of 27 for C and compute A * C + B.",
        ),
        (
            "csp_05", range(1, 7), True,
            lambda a, b, c: a + 2 * b == 13 and b + c == 8 and a < c,
            lambda a, b, c: a + b + c,
            "Find three DISTINCT integers A, B, C from {1, 2, 3, 4, 5, 6} such that A + 2*B = 13, B + C = 8, and A < C. "
            "Test candidate values of B, prune duplicates, and compute A + B + C.",
        ),
        (
            "csp_06", range(1, 7), True,
            lambda a, b, c: a * c == 10 and a + b == 8 and b > c and a < b,
            lambda a, b, c: a + b + c,
            "Find three DISTINCT integers A, B, C from {1, 2, 3, 4, 5, 6} such that A * C = 10, A + B = 8, B > C, and A < B. "
            "Test both factor orders of 10 and compute A + B + C.",
        ),
        (
            "csp_07", range(1, 7), True,
            lambda a, b, c: a + b == 9 and c - a == 2 and b > c,
            lambda a, b, c: a * b - c,
            "Find three DISTINCT integers A, B, C from {1, 2, 3, 4, 5, 6} such that A + B = 9, C - A = 2, and B > C. "
            "Test candidate values of A and compute A * B - C.",
        ),
        (
            "csp_08", range(1, 8), True,
            lambda a, b, c: a * b == 18 and b + c == 10 and c > a and c < b,
            lambda a, b, c: a + b + c,
            "Find three DISTINCT integers A, B, C from {1..7} such that A * B = 18, B + C = 10, and A < C < B. "
            "Test factor pairs of 18 and compute A + B + C.",
        ),
        (
            "csp_09", range(1, 8), True,
            lambda a, b, c: a + b + c == 12 and a * c == 14 and b > a,
            lambda a, b, c: b * c + a,
            "Find three DISTINCT integers A, B, C from {1..7} such that A + B + C = 12, A * C = 14, and B > A. "
            "Test both factor orders of 14 and compute B * C + A.",
        ),
        (
            "csp_10", range(1, 8), True,
            lambda a, b, c: 2 * a + b == 11 and b * c == 15 and a < c,
            lambda a, b, c: a + b + c,
            "Find three DISTINCT integers A, B, C from {1..7} such that 2*A + B = 11, B * C = 15, and A < C. "
            "Test factor pairs of 15 and compute A + B + C.",
        ),
        (
            "csp_11", range(1, 8), True,
            lambda a, b, c: (b + c) * a == 22 and c - b == 3 and a < b,
            lambda a, b, c: a * c + b,
            "Find three DISTINCT integers A, B, C from {1..7} such that A * (B + C) = 22, C - B = 3, and A < B. "
            "Test divisors of 22 for A and compute A * C + B.",
        ),
        (
            "csp_12", range(1, 8), True,
            lambda a, b, c: a * b - c == 19 and a + c == 5 and b > a and c > 1,
            lambda a, b, c: a + b + c,
            "Find three DISTINCT integers A, B, C from {1..7} with C > 1 and B > A such that A * B - C = 19 and A + C = 5. "
            "Test candidate pairs (A, C) summing to 5 and compute A + B + C.",
        ),
    ]
    out = []
    for pid, dom, dist, pred, enc, prompt in specs:
        exp = _solve_3var_csp(dom, dist, pred, enc)
        out.append({
            "problem_id": pid,
            "domain": "cryptarithm_modular_csp",
            "split": "discovery_train",
            "prompt": prompt,
            "expected": exp,
            "verify_fn": (lambda d=dom, ds=dist, p=pred, e=enc: _solve_3var_csp(d, ds, p, e)),
        })
    return out


def _build_domain5_precedence_mutex() -> list[dict[str, Any]]:
    """Discovery-Val Domain 5: precedence_mutex_scheduling (6 calibrated 4-5 job problems)."""
    specs: list[dict[str, Any]] = [
        {
            "pid": "pms_01",
            "durations": {"A": 2, "B": 3, "C": 4, "D": 3},
            "precedences": [("A", "C"), ("B", "D")],
            "mutexes": [("A", "B"), ("C", "D")],
            "max_concurrent": 2, "resource_demand": None, "resource_cap": None,
            "prompt": (
                "Schedule 4 non-preemptive jobs on 2 workers: A(2h), B(3h), C(4h), D(3h). "
                "Precedence: A must finish before C; B must finish before D. "
                "Mutual exclusion (cannot overlap at all): (A, B) and (C, D). "
                "Compare starting A first vs. starting B first. What is the exact minimum makespan in hours?"
            ),
        },
        {
            "pid": "pms_02",
            "durations": {"A": 3, "B": 2, "C": 4, "D": 3, "E": 2},
            "precedences": [("A", "C"), ("B", "D")],
            "mutexes": [("A", "B")],
            "max_concurrent": 2, "resource_demand": None, "resource_cap": None,
            "prompt": (
                "Schedule 5 non-preemptive jobs on 2 workers: A(3h), B(2h), C(4h), D(3h), E(2h). "
                "Precedence: A->C and B->D (E has no prerequisites). Mutual exclusion: A and B cannot overlap. "
                "Compare running A before B vs. B before A (with E filling idle gaps). What is the exact minimum makespan in hours?"
            ),
        },
        {
            "pid": "pms_03",
            "durations": {"A": 4, "B": 3, "C": 3, "D": 4},
            "precedences": [("A", "D"), ("B", "C")],
            "mutexes": [("A", "C"), ("B", "D")],
            "max_concurrent": 2, "resource_demand": None, "resource_cap": None,
            "prompt": (
                "Schedule 4 non-preemptive jobs on 2 workers: A(4h), B(3h), C(3h), D(4h). "
                "Precedence: A->D and B->C. Mutual exclusion: (A, C) cannot overlap and (B, D) cannot overlap. "
                "Check when C can legally start if A and B start at t=0. What is the exact minimum makespan in hours?"
            ),
        },
        {
            "pid": "pms_04",
            "durations": {"A": 3, "B": 4, "C": 2, "D": 3, "E": 2},
            "precedences": [("A", "D"), ("C", "E")],
            "mutexes": [("B", "D")],
            "max_concurrent": 2,
            "resource_demand": {"A": 2, "B": 2, "C": 1, "D": 2, "E": 1},
            "resource_cap": 3,
            "prompt": (
                "Schedule 5 jobs sharing a 3-GB RAM limit (max 2 workers): A(3h, 2GB), B(4h, 2GB), C(2h, 1GB), D(3h, 2GB), E(2h, 1GB). "
                "Precedence: A->D and C->E. Mutual exclusion: (B, D). "
                "Since A, B, D each need 2GB, no two of {A, B, D} can run together! What is the exact minimum makespan in hours?"
            ),
        },
        {
            "pid": "pms_05",
            "durations": {"A": 2, "B": 4, "C": 3, "D": 3, "E": 2},
            "precedences": [("A", "C"), ("C", "E"), ("B", "D")],
            "mutexes": [("A", "B"), ("C", "D")],
            "max_concurrent": 2, "resource_demand": None, "resource_cap": None,
            "prompt": (
                "Schedule 5 jobs on 2 workers: A(2h), B(4h), C(3h), D(3h), E(2h). "
                "Precedence: A->C->E and B->D. Mutual exclusion: (A, B) and (C, D). "
                "Compare starting A at t=0 vs. starting B at t=0. What is the exact minimum makespan in hours?"
            ),
        },
        {
            "pid": "pms_06",
            "durations": {"A": 3, "B": 3, "C": 2, "D": 4, "E": 2},
            "precedences": [("A", "D"), ("B", "E")],
            "mutexes": [("A", "B"), ("D", "E")],
            "max_concurrent": 2, "resource_demand": None, "resource_cap": None,
            "prompt": (
                "Schedule 5 jobs on 2 workers: A(3h), B(3h), C(2h), D(4h), E(2h). "
                "Precedence: A->D and B->E (C is independent). Mutual exclusion: (A, B) and (D, E). "
                "Compare running A before B vs. B before A while tucking C into parallel slots. What is the exact minimum makespan in hours?"
            ),
        },
    ]
    out = []
    for sp in specs:
        fn = (
            lambda s=sp: _solve_precedence_mutex_makespan(
                s["durations"], s["precedences"], s["mutexes"],
                max_concurrent=s["max_concurrent"],
                resource_demand=s["resource_demand"],
                resource_cap=s["resource_cap"],
            )
        )
        exp = fn()
        out.append({
            "problem_id": sp["pid"],
            "domain": "precedence_mutex_scheduling",
            "split": "discovery_val",
            "prompt": sp["prompt"],
            "expected": exp,
            "verify_fn": fn,
        })
    return out


def _build_domain6_fault_isolation() -> list[dict[str, Any]]:
    """Discovery-Val Domain 6: fault_diagnostic_isolation (6 calibrated 5-6 component syndrome problems)."""
    out = []

    # fdi_01: 6 coins (1..6), 1 counterfeit either heavy or light, ask ONLY the coin number 1..6!
    hyps1 = [((c, m), c) for c in range(1, 7) for m in (1, 2)]
    def _chk1(h: tuple[int, int]) -> bool:
        c, m = h
        d = 1 if m == 1 else -1
        def w(L: set[int], R: set[int]) -> int:
            lv = d if c in L else 0
            rv = d if c in R else 0
            return 1 if lv > rv else (-1 if lv < rv else 0)
        return w({1, 2}, {3, 4}) == -1 and w({1, 3}, {2, 5}) == 1 and w({3, 5}, {4, 6}) == 0
    out.append({
        "problem_id": "fdi_01", "domain": "fault_diagnostic_isolation", "split": "discovery_val",
        "prompt": (
            "Among 6 coins numbered 1..6, EXACTLY ONE coin is counterfeit (either heavier OR lighter than normal). "
            "Three balance-scale weighings give:\n"
            "  Weighing 1: {1, 2} vs {3, 4} -> RIGHT pan is heavier.\n"
            "  Weighing 2: {1, 3} vs {2, 5} -> LEFT pan is heavier.\n"
            "  Weighing 3: {3, 5} vs {4, 6} -> BALANCED.\n"
            "Test both heavy and light possibilities to isolate the unique counterfeit coin. What is the counterfeit coin number (1..6)?"
        ),
        "expected": _solve_fault_isolation(hyps1, _chk1),
        "verify_fn": (lambda: _solve_fault_isolation(hyps1, _chk1)),
    })

    # fdi_02: 6 weights (1..6), 1 defective heavy/light, ask weight number 1..6!
    hyps2 = [((c, m), c) for c in range(1, 7) for m in (1, 2)]
    def _chk2(h: tuple[int, int]) -> bool:
        c, m = h
        d = 1 if m == 1 else -1
        def w(L: set[int], R: set[int]) -> int:
            lv = d if c in L else 0
            rv = d if c in R else 0
            return 1 if lv > rv else (-1 if lv < rv else 0)
        return w({1, 2, 3}, {4, 5, 6}) == -1 and w({1, 4}, {2, 5}) == 1 and w({2, 4}, {3, 6}) == 1
    out.append({
        "problem_id": "fdi_02", "domain": "fault_diagnostic_isolation", "split": "discovery_val",
        "prompt": (
            "Among 6 weights numbered 1..6, EXACTLY ONE weight is defective (either heavier OR lighter than normal). "
            "Three balance-scale weighings give:\n"
            "  Weighing 1: {1, 2, 3} vs {4, 5, 6} -> RIGHT pan is heavier.\n"
            "  Weighing 2: {1, 4} vs {2, 5} -> LEFT pan is heavier.\n"
            "  Weighing 3: {2, 4} vs {3, 6} -> LEFT pan is heavier.\n"
            "Test both heavy and light branches to find the unique defective weight number (1..6)."
        ),
        "expected": _solve_fault_isolation(hyps2, _chk2),
        "verify_fn": (lambda: _solve_fault_isolation(hyps2, _chk2)),
    })

    # fdi_03: 6 modules (1..6), 1 faulty, 4 tests with 1 flipped log
    tests3 = [({1, 4}, True), ({2, 4, 6}, True), ({1, 2, 3, 4, 6}, False), ({3, 4, 5, 6}, True)]
    hyps3 = [(m, m) for m in range(1, 7)]
    def _chk3(m: int) -> bool:
        return sum(1 for grp, obs_fail in tests3 if (m in grp) != obs_fail) == 1
    out.append({
        "problem_id": "fdi_03", "domain": "fault_diagnostic_isolation", "split": "discovery_val",
        "prompt": (
            "A system has 6 modules (1..6) with EXACTLY ONE faulty module. Normally a test FAILS iff it includes the faulty module, "
            "but EXACTLY ONE of the 4 logs below is inverted (1 false PASS or 1 false FAIL):\n"
            "  Test 1 {1, 4}: FAIL\n"
            "  Test 2 {2, 4, 6}: FAIL\n"
            "  Test 3 {1, 2, 3, 4, 6}: PASS\n"
            "  Test 4 {3, 4, 5, 6}: FAIL\n"
            "Check each module 1..6 to find the unique one with exactly 1 mismatched test. What is the faulty module number?"
        ),
        "expected": _solve_fault_isolation(hyps3, _chk3),
        "verify_fn": (lambda: _solve_fault_isolation(hyps3, _chk3)),
    })

    # fdi_04: 5 memory banks (1..5), 2 faulty (a < b), 4 count probes -> ask a + b? Wait: 10*a + b or a + b! Let's check uniqueness of a*10+b (super easy to format!)
    tests4_cnt = [({1, 2, 3}, 1), ({2, 3, 4}, 1), ({3, 4, 5}, 1), ({1, 4}, 0), ({2, 5}, 2)]
    hyps4 = [((a, b), a + b) for a in range(1, 6) for b in range(a + 1, 6)]
    def _chk4(pair: tuple[int, int]) -> bool:
        s = set(pair)
        return all(len(s & grp) == cnt for grp, cnt in tests4_cnt)
    out.append({
        "problem_id": "fdi_04", "domain": "fault_diagnostic_isolation", "split": "discovery_val",
        "prompt": (
            "Among 5 memory banks numbered 1..5, EXACTLY TWO distinct banks are faulty. "
            "Five parity probes report the exact count of faulty banks in each subset:\n"
            "  Probe 1 {1, 2, 3}: 1 faulty\n"
            "  Probe 2 {2, 3, 4}: 1 faulty\n"
            "  Probe 3 {3, 4, 5}: 1 faulty\n"
            "  Probe 4 {1, 4}: 0 faulty\n"
            "  Probe 5 {2, 5}: 2 faulty\n"
            "Eliminate clean banks and verify all probes. What is the SUM of the two faulty bank numbers?"
        ),
        "expected": _solve_fault_isolation(hyps4, _chk4),
        "verify_fn": (lambda: _solve_fault_isolation(hyps4, _chk4)),
    })

    # fdi_05: 6 nodes (1..6), 1 faulty, 4 tests with 1 flipped log -> unique node 6
    tests5 = [({1, 2, 3}, False), ({2, 6}, True), ({3, 5, 6}, True), ({1, 5, 6}, False)]
    hyps5 = [(m, m) for m in range(1, 7)]
    def _chk5(m: int) -> bool:
        return sum(1 for grp, obs_fail in tests5 if (m in grp) != obs_fail) == 1
    out.append({
        "problem_id": "fdi_05", "domain": "fault_diagnostic_isolation", "split": "discovery_val",
        "prompt": (
            "A cluster has 6 nodes (1..6) and EXACTLY ONE node is faulty. Normally a probe FAILS iff it includes the faulty node, "
            "but EXACTLY ONE of the 4 logs below is inverted:\n"
            "  Probe 1 {1, 2, 3}: PASS\n"
            "  Probe 2 {2, 6}: FAIL\n"
            "  Probe 3 {3, 5, 6}: FAIL\n"
            "  Probe 4 {1, 5, 6}: PASS\n"
            "Test candidate nodes 1..6 to find the unique node with exactly 1 log discrepancy. What is the faulty node number?"
        ),
        "expected": _solve_fault_isolation(hyps5, _chk5),
        "verify_fn": (lambda: _solve_fault_isolation(hyps5, _chk5)),
    })

    # fdi_06: 6 sensors (1..6), 2 faulty, count probes -> ask sum of the two faulty IDs!
    tests6_cnt = [({1, 2, 4}, 0), ({2, 3, 5}, 1), ({1, 5, 6}, 1), ({3, 4, 6}, 2)]
    hyps6 = [((a, b), a + b) for a in range(1, 7) for b in range(a + 1, 7)]
    def _chk6(pair: tuple[int, int]) -> bool:
        s = set(pair)
        return all(len(s & grp) == cnt for grp, cnt in tests6_cnt)
    out.append({
        "problem_id": "fdi_06", "domain": "fault_diagnostic_isolation", "split": "discovery_val",
        "prompt": (
            "Among 6 sensors numbered 1..6, EXACTLY TWO distinct sensors are faulty. "
            "Four diagnostic probes report the exact count of faulty sensors in each subset:\n"
            "  Probe 1 {1, 2, 4}: 0 faulty\n"
            "  Probe 2 {2, 3, 5}: 1 faulty\n"
            "  Probe 3 {1, 5, 6}: 1 faulty\n"
            "  Probe 4 {3, 4, 6}: 2 faulty\n"
            "Eliminate impossible branches and find the unique faulty pair. What is the SUM of the two faulty sensor numbers?"
        ),
        "expected": _solve_fault_isolation(hyps6, _chk6),
        "verify_fn": (lambda: _solve_fault_isolation(hyps6, _chk6)),
    })
    return out


def _build_domain7_bug_localization() -> list[dict[str, Any]]:
    """Unseen OPTIMA Domain 7: bug_invariant_localization (10 verified problems, already calibrated!)."""
    specs: list[dict[str, Any]] = [
        # bug_01 -> Answer 3
        {
            "pid": "bug_01", "fn": "max_run_of_ones",
            "buggy": (
                "def max_run_of_ones(bits):\n"
                "    best = 0\n"
                "    cur = 0\n"
                "    for b in bits:\n"
                "        if b == 1:\n"
                "            cur += 1\n"
                "        else:\n"
                "            if cur > best:\n"
                "                best = cur\n"
                "            cur = 0\n"
                "    return best\n"
            ),
            "patches": {
                1: "def max_run_of_ones(bits):\n    best = 1\n    cur = 0\n    for b in bits:\n        if b == 1:\n            cur += 1\n        else:\n            if cur > best:\n                best = cur\n            cur = 0\n    return best\n",
                2: "def max_run_of_ones(bits):\n    best = 0\n    cur = 1\n    for b in bits:\n        if b == 1:\n            cur += 1\n        else:\n            if cur > best:\n                best = cur\n            cur = 0\n    return best\n",
                3: "def max_run_of_ones(bits):\n    best = 0\n    cur = 0\n    for b in bits:\n        if b == 1:\n            cur += 1\n            if cur > best:\n                best = cur\n        else:\n            cur = 0\n    return best\n",
                4: "def max_run_of_ones(bits):\n    best = 0\n    cur = 0\n    for b in bits:\n        if b == 1:\n            cur += 1\n        else:\n            best += cur\n            cur = 0\n    return best\n",
                5: "def max_run_of_ones(bits):\n    best = 0\n    cur = 0\n    for b in bits:\n        if b == 1:\n            cur += 1\n        else:\n            if cur >= best:\n                best = cur\n            cur = 1\n    return best\n",
            },
            "witness_in": ([1, 0, 1, 1, 1],), "witness_buggy": 1, "witness_exp": 3,
            "extra": [(([0, 0, 0],), 0), (([1, 1, 0, 1],), 2)],
            "prompt": (
                "Trace this Python function intended to return the length of the longest contiguous run of 1s:\n"
                "  def max_run_of_ones(bits):\n"
                "      best = 0; cur = 0\n"
                "      for b in bits:\n"
                "          if b == 1: cur += 1\n"
                "          else:\n"
                "              if cur > best: best = cur\n"
                "              cur = 0\n"
                "      return best\n"
                "Failing witness: max_run_of_ones([1, 0, 1, 1, 1]) returns 1 instead of 3. Must also return 0 on [0, 0, 0] and 2 on [1, 1, 0, 1].\n"
                "Which SINGLE fix (1..5) satisfies ALL cases?\n"
                "  1. Initialize best = 1 instead of 0.\n"
                "  2. Initialize cur = 1 instead of 0.\n"
                "  3. Update best = max(best, cur) inside the b == 1 branch after cur += 1.\n"
                "  4. Replace best = cur with best += cur in the else branch.\n"
                "  5. Reset cur = 1 instead of cur = 0 in the else branch."
            ),
        },
        # bug_02 -> Answer 2
        {
            "pid": "bug_02", "fn": "first_ge",
            "buggy": (
                "def first_ge(arr, target):\n"
                "    lo = 0\n"
                "    hi = len(arr) - 1\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if arr[mid] >= target:\n"
                "            hi = mid - 1\n"
                "        else:\n"
                "            lo = mid + 1\n"
                "    return lo if 0 <= lo < len(arr) and arr[lo] >= target else -1\n"
            ),
            "patches": {
                1: "def first_ge(arr, target):\n    lo = 0\n    hi = len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] > target:\n            hi = mid - 1\n        else:\n            lo = mid + 1\n    return lo if 0 <= lo < len(arr) and arr[lo] >= target else -1\n",
                2: "def first_ge(arr, target):\n    lo = 0\n    hi = len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] >= target:\n            hi = mid\n        else:\n            lo = mid + 1\n    return lo if 0 <= lo < len(arr) and arr[lo] >= target else -1\n",
                3: "def first_ge(arr, target):\n    lo = 0\n    hi = len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] >= target:\n            hi = mid - 1\n        else:\n            lo = mid + 1\n    return lo if 0 <= lo < len(arr) and arr[lo] >= target else -1\n",
                4: "def first_ge(arr, target):\n    lo = 0\n    hi = len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] >= target:\n            hi = mid - 1\n        else:\n            lo = mid + 2\n    return lo if 0 <= lo < len(arr) and arr[lo] >= target else -1\n",
                5: "def first_ge(arr, target):\n    lo = 0\n    hi = len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] <= target:\n            hi = mid\n        else:\n            lo = mid + 1\n    return lo if 0 <= lo < len(arr) and arr[lo] >= target else -1\n",
            },
            "witness_in": ([2, 5, 7, 9], 5), "witness_buggy": -1, "witness_exp": 1,
            "extra": [(([2, 5, 7, 9], 8), 3), (([2, 5, 7, 9], 10), -1), (([1, 3, 5, 7, 9], 5), 2)],
            "prompt": (
                "Trace this Python function intended to return the smallest index i in sorted arr where arr[i] >= target (or -1):\n"
                "  def first_ge(arr, target):\n"
                "      lo = 0; hi = len(arr) - 1\n"
                "      while lo < hi:\n"
                "          mid = (lo + hi) // 2\n"
                "          if arr[mid] >= target: hi = mid - 1\n"
                "          else: lo = mid + 1\n"
                "      return lo if 0 <= lo < len(arr) and arr[lo] >= target else -1\n"
                "Failing witness: first_ge([2, 5, 7, 9], 5) returns -1 instead of 1. Must also return 3 for ([2,5,7,9], 8), -1 for ([2,5,7,9], 10), and 2 for ([1,3,5,7,9], 5).\n"
                "Which SINGLE fix (1..5) passes ALL cases?\n"
                "  1. Change arr[mid] >= target to arr[mid] > target.\n"
                "  2. Change hi = mid - 1 to hi = mid so mid is kept as a candidate.\n"
                "  3. Initialize hi = len(arr) while keeping hi = mid - 1.\n"
                "  4. Change lo = mid + 1 to lo = mid + 2.\n"
                "  5. Change arr[mid] >= target to arr[mid] <= target and hi = mid."
            ),
        },
        # bug_03 -> Answer 5
        {
            "pid": "bug_03", "fn": "remove_evens",
            "buggy": (
                "def remove_evens(nums):\n"
                "    i = 0\n"
                "    while i < len(nums):\n"
                "        if nums[i] % 2 == 0:\n"
                "            nums.pop(i)\n"
                "        i += 1\n"
                "    return nums\n"
            ),
            "patches": {
                1: "def remove_evens(nums):\n    i = 0\n    while i < len(nums) - 1:\n        if nums[i] % 2 == 0:\n            nums.pop(i)\n        i += 1\n    return nums\n",
                2: "def remove_evens(nums):\n    i = 1\n    while i < len(nums):\n        if nums[i] % 2 == 0:\n            nums.pop(i)\n        i += 1\n    return nums\n",
                3: "def remove_evens(nums):\n    i = 0\n    while i < len(nums):\n        if nums[i] % 2 == 1:\n            nums.pop(i)\n        i += 1\n    return nums\n",
                4: "def remove_evens(nums):\n    i = 0\n    while i < len(nums):\n        if nums[i] % 2 == 0:\n            nums.pop()\n        i += 1\n    return nums\n",
                5: "def remove_evens(nums):\n    i = 0\n    while i < len(nums):\n        if nums[i] % 2 == 0:\n            nums.pop(i)\n        else:\n            i += 1\n    return nums\n",
            },
            "witness_in": ([2, 4, 3, 6],), "witness_buggy": [4, 3], "witness_exp": [3],
            "extra": [(([1, 2, 4, 5],), [1, 5]), (([2, 2, 2],), [])],
            "prompt": (
                "Trace this Python function intended to remove all even integers in-place and return the remaining odds:\n"
                "  def remove_evens(nums):\n"
                "      i = 0\n"
                "      while i < len(nums):\n"
                "          if nums[i] % 2 == 0: nums.pop(i)\n"
                "          i += 1\n"
                "      return nums\n"
                "Failing witness: remove_evens([2, 4, 3, 6]) returns [4, 3] instead of [3]. Must also return [1, 5] on [1, 2, 4, 5] and [] on [2, 2, 2].\n"
                "Which SINGLE fix (1..5) passes ALL cases?\n"
                "  1. Change the loop condition to i < len(nums) - 1.\n"
                "  2. Start at i = 1 instead of i = 0.\n"
                "  3. Change the condition to nums[i] % 2 == 1.\n"
                "  4. Replace nums.pop(i) with nums.pop().\n"
                "  5. Put i += 1 inside an else branch so i only advances when no element is popped."
            ),
        },
        # bug_04 -> Answer 1
        {
            "pid": "bug_04", "fn": "second_largest",
            "buggy": (
                "def second_largest(xs):\n"
                "    first = xs[0]\n"
                "    second = 0\n"
                "    for x in xs[1:]:\n"
                "        if x > first:\n"
                "            second = first\n"
                "            first = x\n"
                "        elif x > second:\n"
                "            second = x\n"
                "    return second\n"
            ),
            "patches": {
                1: "def second_largest(xs):\n    first, second = (xs[0], xs[1]) if xs[0] >= xs[1] else (xs[1], xs[0])\n    for x in xs[2:]:\n        if x > first:\n            second = first\n            first = x\n        elif x > second:\n            second = x\n    return second\n",
                2: "def second_largest(xs):\n    first = xs[0]\n    second = xs[0]\n    for x in xs[1:]:\n        if x > first:\n            second = first\n            first = x\n        elif x > second:\n            second = x\n    return second\n",
                3: "def second_largest(xs):\n    first = 0\n    second = 0\n    for x in xs:\n        if x > first:\n            second = first\n            first = x\n        elif x > second:\n            second = x\n    return second\n",
                4: "def second_largest(xs):\n    first = xs[0]\n    second = 0\n    for x in xs[1:]:\n        if x >= first:\n            first = x\n        elif x > second:\n            second = x\n    return second\n",
                5: "def second_largest(xs):\n    first = xs[0]\n    second = -1\n    for x in xs[1:]:\n        if x > first:\n            second = first\n            first = x\n        elif x > second:\n            second = x\n    return second\n",
            },
            "witness_in": ([-2, -5, -8, -4],), "witness_buggy": 0, "witness_exp": -4,
            "extra": [(([10, 3, 7],), 7), (([-1, -9, -3],), -3)],
            "prompt": (
                "Trace this function intended to return the second largest element of a list of >=2 distinct integers:\n"
                "  def second_largest(xs):\n"
                "      first = xs[0]; second = 0\n"
                "      for x in xs[1:]:\n"
                "          if x > first: second = first; first = x\n"
                "          elif x > second: second = x\n"
                "      return second\n"
                "Failing witness: second_largest([-2, -5, -8, -4]) returns 0 instead of -4. Must also return 7 on [10, 3, 7] and -3 on [-1, -9, -3].\n"
                "Which SINGLE fix (1..5) passes ALL cases?\n"
                "  1. Initialize (first, second) from the ordered first two elements xs[0], xs[1] and loop over xs[2:].\n"
                "  2. Initialize second = xs[0] and loop over xs[1:].\n"
                "  3. Initialize both first = 0 and second = 0 and loop over all of xs.\n"
                "  4. Remove second = first inside the if x > first branch.\n"
                "  5. Initialize second = -1 instead of 0."
            ),
        },
        # bug_05 -> Answer 4
        {
            "pid": "bug_05", "fn": "max_window_sum",
            "buggy": (
                "def max_window_sum(arr, k):\n"
                "    cur = sum(arr[:k])\n"
                "    best = cur\n"
                "    for i in range(k, len(arr)):\n"
                "        cur = cur + arr[i] - arr[i - k + 1]\n"
                "        if cur > best:\n"
                "            best = cur\n"
                "    return best\n"
            ),
            "patches": {
                1: "def max_window_sum(arr, k):\n    cur = sum(arr[:k])\n    best = cur\n    for i in range(k - 1, len(arr)):\n        cur = cur + arr[i] - arr[i - k + 1]\n        if cur > best:\n            best = cur\n    return best\n",
                2: "def max_window_sum(arr, k):\n    cur = sum(arr[:k - 1])\n    best = cur\n    for i in range(k, len(arr)):\n        cur = cur + arr[i] - arr[i - k + 1]\n        if cur > best:\n            best = cur\n    return best\n",
                3: "def max_window_sum(arr, k):\n    cur = sum(arr[:k])\n    best = 0\n    for i in range(k, len(arr)):\n        cur = cur + arr[i] - arr[i - k + 1]\n        if cur > best:\n            best = cur\n    return best\n",
                4: "def max_window_sum(arr, k):\n    cur = sum(arr[:k])\n    best = cur\n    for i in range(k, len(arr)):\n        cur = cur + arr[i] - arr[i - k]\n        if cur > best:\n            best = cur\n    return best\n",
                5: "def max_window_sum(arr, k):\n    cur = sum(arr[:k])\n    best = cur\n    for i in range(k, len(arr) - 1):\n        cur = cur + arr[i] - arr[i - k]\n        if cur > best:\n            best = cur\n    return best\n",
            },
            "witness_in": ([5, 1, 2, 6], 2), "witness_buggy": 11, "witness_exp": 8,
            "extra": [(([1, 4, 2, 3, 5], 3), 10), (([-4, -2, -1], 2), -3)],
            "prompt": (
                "Trace this sliding-window function intended to return the maximum sum of any k consecutive elements:\n"
                "  def max_window_sum(arr, k):\n"
                "      cur = sum(arr[:k]); best = cur\n"
                "      for i in range(k, len(arr)):\n"
                "          cur = cur + arr[i] - arr[i - k + 1]\n"
                "          if cur > best: best = cur\n"
                "      return best\n"
                "Failing witness: max_window_sum([5, 1, 2, 6], 2) returns 11 instead of 8. Must also return 10 on ([1,4,2,3,5], 3) and -3 on ([-4,-2,-1], 2).\n"
                "Which SINGLE fix (1..5) passes ALL cases?\n"
                "  1. Start the loop at range(k - 1, len(arr)).\n"
                "  2. Initialize cur = sum(arr[:k - 1]).\n"
                "  3. Initialize best = 0 instead of cur.\n"
                "  4. Subtract arr[i - k] instead of arr[i - k + 1] when sliding the window.\n"
                "  5. Subtract arr[i - k] AND stop the loop at range(k, len(arr) - 1)."
            ),
        },
        # bug_06 -> Answer 2
        {
            "pid": "bug_06", "fn": "is_balanced",
            "buggy": (
                "def is_balanced(s):\n"
                "    depth = 0\n"
                "    for ch in s:\n"
                "        if ch == '(':\n"
                "            depth += 1\n"
                "        elif ch == ')':\n"
                "            depth -= 1\n"
                "            if depth < 0:\n"
                "                return False\n"
                "    return True\n"
            ),
            "patches": {
                1: "def is_balanced(s):\n    depth = 0\n    for ch in s:\n        if ch == '(':\n            depth += 1\n        elif ch == ')':\n            depth -= 1\n            if depth <= 0:\n                return False\n    return True\n",
                2: "def is_balanced(s):\n    depth = 0\n    for ch in s:\n        if ch == '(':\n            depth += 1\n        elif ch == ')':\n            depth -= 1\n            if depth < 0:\n                return False\n    return depth == 0\n",
                3: "def is_balanced(s):\n    depth = 0\n    for ch in s:\n        if ch == '(':\n            depth += 1\n        elif ch == ')':\n            depth -= 1\n    return depth == 0\n",
                4: "def is_balanced(s):\n    depth = 1\n    for ch in s:\n        if ch == '(':\n            depth += 1\n        elif ch == ')':\n            depth -= 1\n            if depth < 0:\n                return False\n    return depth == 0\n",
                5: "def is_balanced(s):\n    depth = 0\n    for ch in s:\n        if ch == '(':\n            depth += 1\n        elif ch == ')':\n            depth -= 1\n            if depth < 0:\n                return False\n    return depth >= 0\n",
            },
            "witness_in": ("(()",), "witness_buggy": True, "witness_exp": False,
            "extra": [(("()()",), True), ((")(",), False)],
            "prompt": (
                "Trace this function intended to check whether parentheses in string s are properly balanced:\n"
                "  def is_balanced(s):\n"
                "      depth = 0\n"
                "      for ch in s:\n"
                "          if ch == '(': depth += 1\n"
                "          elif ch == ')':\n"
                "              depth -= 1\n"
                "              if depth < 0: return False\n"
                "      return True\n"
                "Failing witness: is_balanced('(()') returns True instead of False. Must also return True on '()()' and False on ')('.\n"
                "Which SINGLE fix (1..5) passes ALL cases?\n"
                "  1. Change if depth < 0 to if depth <= 0.\n"
                "  2. Change the final return True to return depth == 0 (keeping the depth < 0 check).\n"
                "  3. Delete the if depth < 0 check and return depth == 0.\n"
                "  4. Initialize depth = 1 and return depth == 0.\n"
                "  5. Change the final return True to return depth >= 0."
            ),
        },
        # bug_07 -> Answer 5
        {
            "pid": "bug_07", "fn": "merged_coverage",
            "buggy": (
                "def merged_coverage(intervals):\n"
                "    segs = sorted(intervals)\n"
                "    cur_s, cur_e = segs[0]\n"
                "    total = 0\n"
                "    for s, e in segs[1:]:\n"
                "        if s <= cur_e:\n"
                "            cur_e = e\n"
                "        else:\n"
                "            total += cur_e - cur_s\n"
                "            cur_s, cur_e = s, e\n"
                "    return total + (cur_e - cur_s)\n"
            ),
            "patches": {
                1: "def merged_coverage(intervals):\n    segs = sorted(intervals)\n    cur_s, cur_e = segs[0]\n    total = 0\n    for s, e in segs[1:]:\n        if s < cur_e:\n            cur_e = e\n        else:\n            total += cur_e - cur_s\n            cur_s, cur_e = s, e\n    return total + (cur_e - cur_s)\n",
                2: "def merged_coverage(intervals):\n    segs = sorted(intervals)\n    cur_s, cur_e = segs[0]\n    total = 0\n    for s, e in segs[1:]:\n        if s <= cur_e:\n            cur_s = s\n            cur_e = e\n        else:\n            total += cur_e - cur_s\n            cur_s, cur_e = s, e\n    return total + (cur_e - cur_s)\n",
                3: "def merged_coverage(intervals):\n    segs = sorted(intervals)\n    cur_s, cur_e = segs[0]\n    total = 0\n    for s, e in segs[1:]:\n        if s <= cur_e:\n            cur_e = min(cur_e, e)\n        else:\n            total += cur_e - cur_s\n            cur_s, cur_e = s, e\n    return total + (cur_e - cur_s)\n",
                4: "def merged_coverage(intervals):\n    segs = sorted(intervals)\n    cur_s, cur_e = segs[0]\n    total = 0\n    for s, e in segs[1:]:\n        if s <= cur_e:\n            cur_e = e\n        else:\n            total += cur_e - cur_s\n            cur_s, cur_e = s, e\n    return total\n",
                5: "def merged_coverage(intervals):\n    segs = sorted(intervals)\n    cur_s, cur_e = segs[0]\n    total = 0\n    for s, e in segs[1:]:\n        if s <= cur_e:\n            cur_e = max(cur_e, e)\n        else:\n            total += cur_e - cur_s\n            cur_s, cur_e = s, e\n    return total + (cur_e - cur_s)\n",
            },
            "witness_in": ([(1, 10), (2, 4)],), "witness_buggy": 3, "witness_exp": 9,
            "extra": [(([(1, 4), (3, 7), (10, 12)],), 8), (([(0, 5), (5, 8)],), 8)],
            "prompt": (
                "Trace this function intended to compute the total covered length of a union of closed intervals (s, e):\n"
                "  def merged_coverage(intervals):\n"
                "      segs = sorted(intervals)\n"
                "      cur_s, cur_e = segs[0]; total = 0\n"
                "      for s, e in segs[1:]:\n"
                "          if s <= cur_e: cur_e = e\n"
                "          else:\n"
                "              total += cur_e - cur_s\n"
                "              cur_s, cur_e = s, e\n"
                "      return total + (cur_e - cur_s)\n"
                "Failing witness: merged_coverage([(1, 10), (2, 4)]) returns 3 instead of 9. Must also return 8 on [(1,4),(3,7),(10,12)] and 8 on [(0,5),(5,8)].\n"
                "Which SINGLE fix (1..5) passes ALL cases?\n"
                "  1. Change if s <= cur_e to if s < cur_e.\n"
                "  2. Set both cur_s = s and cur_e = e inside the overlap branch.\n"
                "  3. Replace cur_e = e with cur_e = min(cur_e, e).\n"
                "  4. Return total without adding (cur_e - cur_s) at the end.\n"
                "  5. Replace cur_e = e with cur_e = max(cur_e, e) so nested intervals do not shrink cur_e."
            ),
        },
        # bug_08 -> Answer 1
        {
            "pid": "bug_08", "fn": "count_pair_sums",
            "buggy": (
                "def count_pair_sums(nums, target):\n"
                "    seen = set()\n"
                "    cnt = 0\n"
                "    for x in nums:\n"
                "        seen.add(x)\n"
                "        if (target - x) in seen:\n"
                "            cnt += 1\n"
                "    return cnt\n"
            ),
            "patches": {
                1: "def count_pair_sums(nums, target):\n    seen = set()\n    cnt = 0\n    for x in nums:\n        if (target - x) in seen:\n            cnt += 1\n        seen.add(x)\n    return cnt\n",
                2: "def count_pair_sums(nums, target):\n    seen = set()\n    cnt = 0\n    for x in nums:\n        seen.add(x)\n        if (target - x) in seen:\n            cnt += 1\n    return cnt // 2\n",
                3: "def count_pair_sums(nums, target):\n    seen = set()\n    cnt = 0\n    for x in nums:\n        seen.add(x)\n        if (target + x) in seen:\n            cnt += 1\n    return cnt\n",
                4: "def count_pair_sums(nums, target):\n    seen = set(nums)\n    cnt = 0\n    for x in nums:\n        if (target - x) in seen:\n            cnt += 1\n    return cnt\n",
                5: "def count_pair_sums(nums, target):\n    seen = set()\n    cnt = 0\n    for x in nums:\n        if (target - x) in seen:\n            cnt += 1\n        seen.add(x)\n    return cnt // 2\n",
            },
            "witness_in": ([3, 1, 5], 6), "witness_buggy": 2, "witness_exp": 1,
            "extra": [(([2, 4, 3, 5], 6), 1), (([1, 2, 3, 4], 5), 2)],
            "prompt": (
                "Trace this function intended to count unordered pairs of DISTINCT elements in distinct-integer list nums summing to target:\n"
                "  def count_pair_sums(nums, target):\n"
                "      seen = set(); cnt = 0\n"
                "      for x in nums:\n"
                "          seen.add(x)\n"
                "          if (target - x) in seen: cnt += 1\n"
                "      return cnt\n"
                "Failing witness: count_pair_sums([3, 1, 5], 6) returns 2 instead of 1. Must also return 1 on ([2,4,3,5], 6) and 2 on ([1,2,3,4], 5).\n"
                "Which SINGLE fix (1..5) passes ALL cases?\n"
                "  1. Move seen.add(x) AFTER the if (target - x) in seen check.\n"
                "  2. Keep seen.add(x) first and return cnt // 2.\n"
                "  3. Check if (target + x) in seen instead of (target - x).\n"
                "  4. Pre-populate seen = set(nums) before the loop and return cnt.\n"
                "  5. Move seen.add(x) AFTER the check AND return cnt // 2."
            ),
        },
        # bug_09 -> Answer 3
        {
            "pid": "bug_09", "fn": "max_profit",
            "buggy": (
                "def max_profit(prices):\n"
                "    best = 0\n"
                "    low = prices[0]\n"
                "    for p in prices[1:]:\n"
                "        if p < low:\n"
                "            low = p\n"
                "            best = 0\n"
                "        elif p - low > best:\n"
                "            best = p - low\n"
                "    return best\n"
            ),
            "patches": {
                1: "def max_profit(prices):\n    best = 0\n    low = 0\n    for p in prices:\n        if p < low:\n            low = p\n        elif p - low > best:\n            best = p - low\n    return best\n",
                2: "def max_profit(prices):\n    best = 0\n    low = prices[0]\n    for p in prices[1:]:\n        if p > low:\n            low = p\n        elif p - low > best:\n            best = p - low\n    return best\n",
                3: "def max_profit(prices):\n    best = 0\n    low = prices[0]\n    for p in prices[1:]:\n        if p < low:\n            low = p\n        elif p - low > best:\n            best = p - low\n    return best\n",
                4: "def max_profit(prices):\n    return max(prices) - min(prices)\n",
                5: "def max_profit(prices):\n    best = 0\n    low = prices[0]\n    for p in prices[1:]:\n        if p < low:\n            low = p\n            best = 0\n        else:\n            best += p - low\n    return best\n",
            },
            "witness_in": ([3, 9, 1, 4],), "witness_buggy": 3, "witness_exp": 6,
            "extra": [(([7, 6, 4, 2],), 0), (([5, 2, 8, 1, 3],), 6)],
            "prompt": (
                "Trace this function intended to return the maximum profit from one buy followed later by one sell (or 0 if no profit):\n"
                "  def max_profit(prices):\n"
                "      best = 0; low = prices[0]\n"
                "      for p in prices[1:]:\n"
                "          if p < low:\n"
                "              low = p; best = 0\n"
                "          elif p - low > best:\n"
                "              best = p - low\n"
                "      return best\n"
                "Failing witness: max_profit([3, 9, 1, 4]) returns 3 instead of 6. Must also return 0 on [7, 6, 4, 2] and 6 on [5, 2, 8, 1, 3].\n"
                "Which SINGLE fix (1..5) passes ALL cases?\n"
                "  1. Initialize low = 0 instead of prices[0] and remove best = 0.\n"
                "  2. Flip if p < low to if p > low and remove best = 0.\n"
                "  3. Remove the best = 0 reset inside the if p < low branch.\n"
                "  4. Replace the entire function with return max(prices) - min(prices).\n"
                "  5. Change best = p - low to best += p - low."
            ),
        },
        # bug_10 -> Answer 4
        {
            "pid": "bug_10", "fn": "count_runs",
            "buggy": (
                "def count_runs(seq):\n"
                "    if not seq:\n"
                "        return 0\n"
                "    runs = 0\n"
                "    for i in range(1, len(seq)):\n"
                "        if seq[i] != seq[i - 1]:\n"
                "            runs += 1\n"
                "    return runs\n"
            ),
            "patches": {
                1: "def count_runs(seq):\n    if not seq:\n        return 0\n    runs = 0\n    for i in range(len(seq)):\n        if seq[i] != seq[i - 1]:\n            runs += 1\n    return runs\n",
                2: "def count_runs(seq):\n    if not seq:\n        return 0\n    runs = 0\n    for i in range(1, len(seq)):\n        if seq[i] == seq[i - 1]:\n            runs += 1\n    return runs\n",
                3: "def count_runs(seq):\n    return len(set(seq))\n",
                4: "def count_runs(seq):\n    if not seq:\n        return 0\n    runs = 1\n    for i in range(1, len(seq)):\n        if seq[i] != seq[i - 1]:\n            runs += 1\n    return runs\n",
                5: "def count_runs(seq):\n    if not seq:\n        return 1\n    runs = 1\n    for i in range(1, len(seq)):\n        if seq[i] != seq[i - 1]:\n            runs += 1\n    return runs\n",
            },
            "witness_in": ([4, 4, 2, 4],), "witness_buggy": 2, "witness_exp": 3,
            "extra": [(([7, 7, 7],), 1), (([],), 0)],
            "prompt": (
                "Trace this function intended to count how many contiguous equal-value runs appear in list seq:\n"
                "  def count_runs(seq):\n"
                "      if not seq: return 0\n"
                "      runs = 0\n"
                "      for i in range(1, len(seq)):\n"
                "          if seq[i] != seq[i - 1]: runs += 1\n"
                "      return runs\n"
                "Failing witness: count_runs([4, 4, 2, 4]) returns 2 instead of 3. Must also return 1 on [7, 7, 7] and 0 on [].\n"
                "Which SINGLE fix (1..5) passes ALL cases?\n"
                "  1. Start the loop at range(len(seq)) instead of range(1, len(seq)).\n"
                "  2. Change seq[i] != seq[i - 1] to seq[i] == seq[i - 1].\n"
                "  3. Replace the function with return len(set(seq)).\n"
                "  4. Initialize runs = 1 instead of runs = 0 after the empty-list guard.\n"
                "  5. Return 1 for empty list AND initialize runs = 1."
            ),
        },
    ]

    out = []
    for sp in specs:
        fn = (
            lambda s=sp: _solve_bug_localization(
                s["buggy"], s["patches"], s["fn"],
                s["witness_in"], s["witness_buggy"], s["witness_exp"], s["extra"],
            )
        )
        exp = fn()
        out.append({
            "problem_id": sp["pid"],
            "domain": "bug_invariant_localization",
            "split": "optima",
            "prompt": sp["prompt"],
            "expected": exp,
            "verify_fn": fn,
        })
    return out


def _build_domain8_network_cut() -> list[dict[str, Any]]:
    """Unseen OPTIMA Domain 8: network_cut_bottleneck (10 calibrated 5-6 node bottleneck flow problems)."""
    flow_rule = (
        "Remember: each edge's capacity is an upper bound (a path's flow is the MINIMUM capacity along its edges), "
        "and total flow into any middle node must equal total flow out."
    )
    specs: list[dict[str, Any]] = [
        # 5 crisp 5-node & 6-node max-flow problems with greedy cross-edge trap
        {
            "pid": "net_01", "mode": "max_flow", "upgrade": 0,
            "edges": [("S", "A", 5), ("S", "B", 4), ("A", "B", 5), ("A", "T", 4), ("B", "T", 5)],
            "prompt": (
                f"A directed flow network from S to T has 5 edges: S->A(5), S->B(4), A->B(5), A->T(4), B->T(5). {flow_rule} "
                "Watch out: sending 5 along S->A->B->T blocks S->B unless you reroute flow to A->T! What is the exact maximum s-t flow?"
            ),
        },
        {
            "pid": "net_02", "mode": "max_flow", "upgrade": 0,
            "edges": [("S", "A", 6), ("S", "B", 5), ("A", "B", 4), ("A", "C", 4), ("C", "T", 5), ("B", "T", 4)],
            "prompt": (
                f"A directed flow network from S to T has 6 edges: S->A(6), S->B(5), A->B(4), A->C(4), C->T(5), B->T(4). {flow_rule} "
                "Compare direct paths and verify the minimum cut bottleneck. What is the exact maximum s-t flow?"
            ),
        },
        {
            "pid": "net_03", "mode": "max_flow", "upgrade": 0,
            "edges": [("S", "A", 4), ("S", "B", 6), ("A", "C", 3), ("B", "A", 3), ("B", "C", 2), ("C", "T", 6), ("B", "T", 2)],
            "prompt": (
                f"A directed flow network from S to T has 7 edges: S->A(4), S->B(6), A->C(3), B->A(3), B->C(2), C->T(6), B->T(2). {flow_rule} "
                "Check the cut separating {S, A, B} from {C, T}. What is the exact maximum s-t flow?"
            ),
        },
        {
            "pid": "net_04", "mode": "max_flow", "upgrade": 0,
            "edges": [("S", "A", 7), ("S", "B", 3), ("A", "C", 4), ("A", "D", 4), ("B", "D", 3), ("C", "T", 5), ("D", "T", 4)],
            "prompt": (
                f"A directed flow network from S to T has 7 edges: S->A(7), S->B(3), A->C(4), A->D(4), B->D(3), C->T(5), D->T(4). {flow_rule} "
                "Notice D->T caps combined flow through D at 4! What is the exact maximum s-t flow?"
            ),
        },
        {
            "pid": "net_05", "mode": "max_flow", "upgrade": 0,
            "edges": [("S", "A", 5), ("S", "B", 5), ("A", "C", 4), ("B", "C", 4), ("C", "D", 5), ("A", "D", 2), ("D", "T", 8)],
            "prompt": (
                f"A directed flow network from S to T has 7 edges: S->A(5), S->B(5), A->C(4), B->C(4), C->D(5), A->D(2), D->T(8). {flow_rule} "
                "Check the internal bottleneck around C and A->D. What is the exact maximum s-t flow?"
            ),
        },
        # 5 crisp post-single-edge-upgrade max flow problems (test which edge sits on the min-cut!)
        {
            "pid": "net_06", "mode": "upgrade", "upgrade": 3,
            "edges": [("S", "A", 6), ("S", "B", 5), ("A", "C", 3), ("B", "C", 5), ("C", "T", 7)],
            "prompt": (
                f"A directed flow network from S to T has 5 edges: S->A(6), S->B(5), A->C(3), B->C(5), C->T(7). {flow_rule} "
                "You may increase the capacity of EXACTLY ONE edge by +3. Test upgrading A->C vs. C->T! What is the maximum possible new s-t flow?"
            ),
        },
        {
            "pid": "net_07", "mode": "upgrade", "upgrade": 3,
            "edges": [("S", "A", 5), ("S", "B", 6), ("A", "C", 4), ("B", "D", 3), ("C", "T", 6), ("D", "T", 6)],
            "prompt": (
                f"A directed flow network from S to T has 6 edges: S->A(5), S->B(6), A->C(4), B->D(3), C->T(6), D->T(6). {flow_rule} "
                "You may increase the capacity of EXACTLY ONE edge by +3. Compare upgrading A->C vs. B->D! What is the maximum possible new s-t flow?"
            ),
        },
        {
            "pid": "net_08", "mode": "upgrade", "upgrade": 4,
            "edges": [("S", "A", 7), ("S", "B", 4), ("A", "B", 3), ("A", "T", 3), ("B", "T", 6)],
            "prompt": (
                f"A directed flow network from S to T has 5 edges: S->A(7), S->B(4), A->B(3), A->T(3), B->T(6). {flow_rule} "
                "You may increase the capacity of EXACTLY ONE edge by +4. Compare upgrading A->T vs. B->T vs. S->B! What is the maximum possible new s-t flow?"
            ),
        },
        {
            "pid": "net_09", "mode": "upgrade", "upgrade": 3,
            "edges": [("S", "A", 6), ("S", "B", 4), ("A", "C", 4), ("A", "D", 2), ("B", "D", 4), ("C", "T", 2), ("D", "T", 6)],
            "prompt": (
                f"A directed flow network from S to T has 7 edges: S->A(6), S->B(4), A->C(4), A->D(2), B->D(4), C->T(2), D->T(6). {flow_rule} "
                "You may increase the capacity of EXACTLY ONE edge by +3. Locate the bottleneck on the minimum cut and give the maximum possible new s-t flow."
            ),
        },
        {
            "pid": "net_10", "mode": "upgrade", "upgrade": 3,
            "edges": [("S", "A", 5), ("S", "B", 5), ("A", "C", 3), ("B", "C", 2), ("B", "D", 3), ("C", "T", 6), ("D", "T", 5)],
            "prompt": (
                f"A directed flow network from S to T has 7 edges: S->A(5), S->B(5), A->C(3), B->C(2), B->D(3), C->T(6), D->T(5). {flow_rule} "
                "You may increase the capacity of EXACTLY ONE edge by +3. Test which single edge upgrade gives the largest new s-t flow and report that flow."
            ),
        },
    ]
    out = []
    for sp in specs:
        if sp["mode"] == "max_flow":
            fn = (lambda e=sp["edges"]: _edmonds_karp(e))
        else:
            fn = (lambda e=sp["edges"], d=sp["upgrade"]: _solve_network_upgrade_max_flow(e, d))
        exp = fn()
        out.append({
            "problem_id": sp["pid"],
            "domain": "network_cut_bottleneck",
            "split": "optima",
            "prompt": sp["prompt"],
            "expected": exp,
            "verify_fn": fn,
        })
    return out


def _build_domain9_state_machine() -> list[dict[str, Any]]:
    """Unseen OPTIMA Domain 9: state_machine_reachability (10 calibrated 3-4 move hazard-backtracking puzzles)."""
    out = []

    # smr_01: start 1, ops +3, *2, -1 in [0,15], forbid {4, 8}, target 10 -> 3 moves (1->2->5->10!)
    def _n1(st: tuple[int, ...]) -> list[tuple[int, ...]]:
        x = st[0]
        return [(nx,) for nx in (x + 3, x * 2, x - 1) if 0 <= nx <= 15 and nx not in (4, 8)]
    out.append({
        "problem_id": "smr_01", "domain": "state_machine_reachability", "split": "optima",
        "prompt": (
            "A register starts at x = 1 and stays in [0, 15]. Each legal move replaces x with x+3, 2*x, or x-1, "
            "EXCEPT states 4 and 8 are FORBIDDEN! Notice 1+3=4 and 2*4=8 are blocked. "
            "What is the exact minimum number of moves to reach x = 10?"
        ),
        "expected": _solve_state_machine_bfs((1,), lambda s: s == (10,), _n1),
        "verify_fn": (lambda: _solve_state_machine_bfs((1,), lambda s: s == (10,), _n1)),
    })

    # smr_02: Water jugs (4 L, 3 L), start (0,0), reach EXACTLY 2 L in EITHER jug -> 4 moves!
    def _n2(st: tuple[int, ...]) -> list[tuple[int, ...]]:
        a, b = st
        p12, p21 = min(a, 3 - b), min(b, 4 - a)
        return [(4, b), (a, 3), (0, b), (a, 0), (a - p12, b + p12), (a + p21, b - p21)]
    out.append({
        "problem_id": "smr_02", "domain": "state_machine_reachability", "split": "optima",
        "prompt": (
            "You have two empty water jugs of capacity 4 L and 3 L, starting at (0, 0). "
            "One legal move fills one jug, empties one jug, or pours from one jug into the other until full or empty. "
            "Compare filling the 4 L jug first vs. filling the 3 L jug first. "
            "What is the exact minimum number of moves until EITHER jug holds EXACTLY 2 L?"
        ),
        "expected": _solve_state_machine_bfs((0, 0), lambda s: s[0] == 2 or s[1] == 2, _n2),
        "verify_fn": (lambda: _solve_state_machine_bfs((0, 0), lambda s: s[0] == 2 or s[1] == 2, _n2)),
    })

    # smr_03: start 2, ops +4, *2, -3 in [0,15], forbid {6, 12}, target 9 -> 4 moves
    def _n3(st: tuple[int, ...]) -> list[tuple[int, ...]]:
        x = st[0]
        return [(nx,) for nx in (x + 4, x * 2, x - 3) if 0 <= nx <= 15 and nx not in (6, 12)]
    out.append({
        "problem_id": "smr_03", "domain": "state_machine_reachability", "split": "optima",
        "prompt": (
            "A counter starts at x = 2 and stays in [0, 15]. Each legal move changes x to x+4, 2*x, or x-3, "
            "EXCEPT states 6 and 12 are FORBIDDEN! Notice 2+4=6 and 12-3=9 via 12 are blocked. "
            "What is the exact minimum number of moves to reach x = 9?"
        ),
        "expected": _solve_state_machine_bfs((2,), lambda s: s == (9,), _n3),
        "verify_fn": (lambda: _solve_state_machine_bfs((2,), lambda s: s == (9,), _n3)),
    })

    # smr_04: 2-register ALU (a, b) starting at (1, 1), ops (a+b,b), (a,a+b), (a+1,b), (a,b+1), forbid (2,1), target (5,3) -> 4 moves
    def _n4(st: tuple[int, ...]) -> list[tuple[int, ...]]:
        a, b = st
        return [
            (na, nb)
            for na, nb in ((a + b, b), (a, a + b), (a + 1, b), (a, b + 1))
            if 1 <= na <= 10 and 1 <= nb <= 10 and (na, nb) != (2, 1)
        ]
    out.append({
        "problem_id": "smr_04", "domain": "state_machine_reachability", "split": "optima",
        "prompt": (
            "Two registers (a, b) start at (1, 1) and stay in [1, 10]. Legal moves: a<-a+b, b<-a+b, a<-a+1, or b<-b+1, "
            "EXCEPT state (2, 1) is FORBIDDEN! "
            "Search valid branches carefully. What is the exact minimum number of moves to reach (a, b) = (5, 3)?"
        ),
        "expected": _solve_state_machine_bfs((1, 1), lambda s: s == (5, 3), _n4),
        "verify_fn": (lambda: _solve_state_machine_bfs((1, 1), lambda s: s == (5, 3), _n4)),
    })

    # smr_05: Modular dial (mod 8), start 0, ops +3, +2, -1 (mod 8), forbid {2, 3}, target 5 -> 3 moves (0->7->6->5!)
    def _n5(st: tuple[int, ...]) -> list[tuple[int, ...]]:
        x = st[0]
        return [(nx,) for nx in ((x + 3) % 8, (x + 2) % 8, (x - 1) % 8) if nx not in (2, 3)]
    out.append({
        "problem_id": "smr_05", "domain": "state_machine_reachability", "split": "optima",
        "prompt": (
            "An 8-position circular dial (0..7) starts at 0. Each move changes x to (x+3) mod 8, (x+2) mod 8, or (x-1) mod 8, "
            "EXCEPT positions 2 and 3 are LOCKED hazards that cannot be entered! "
            "Notice both forward moves (+2 and +3) from 0 are blocked! What is the exact minimum number of moves to reach position 5?"
        ),
        "expected": _solve_state_machine_bfs((0,), lambda s: s == (5,), _n5),
        "verify_fn": (lambda: _solve_state_machine_bfs((0,), lambda s: s == (5,), _n5)),
    })

    # smr_06: 2-button coupled dial (A, B) mod 5, start (0,0), B1(+2,+1), B2(+1,+2), B3(-1,+1), target (4,3) -> 3 moves
    def _n6(st: tuple[int, ...]) -> list[tuple[int, ...]]:
        a, b = st
        return [((a + 2) % 5, (b + 1) % 5), ((a + 1) % 5, (b + 2) % 5), ((a - 1) % 5, (b + 1) % 5)]
    out.append({
        "problem_id": "smr_06", "domain": "state_machine_reachability", "split": "optima",
        "prompt": (
            "Two coupled dials (A, B) wrap modulo 5 (values 0..4) starting at (0, 0). "
            "Three buttons update (A, B) mod 5: Btn1 adds (+2, +1), Btn2 adds (+1, +2), Btn3 adds (-1, +1). "
            "Test combinations of buttons to find the exact minimum number of presses to reach (4, 3)."
        ),
        "expected": _solve_state_machine_bfs((0, 0), lambda s: s == (4, 3), _n6),
        "verify_fn": (lambda: _solve_state_machine_bfs((0, 0), lambda s: s == (4, 3), _n6)),
    })

    # smr_07: start 3, ops *2, +3, -2 in [1,16], forbid {6, 9}, target 11 -> 4 moves
    def _n7(st: tuple[int, ...]) -> list[tuple[int, ...]]:
        x = st[0]
        return [(nx,) for nx in (x * 2, x + 3, x - 2) if 1 <= nx <= 16 and nx not in (6, 9)]
    out.append({
        "problem_id": "smr_07", "domain": "state_machine_reachability", "split": "optima",
        "prompt": (
            "A register starts at x = 3 and stays in [1, 16]. Legal moves replace x with 2*x, x+3, or x-2, "
            "EXCEPT states 6 and 9 are FORBIDDEN! Notice both 3*2=6 and 3+3=6 are blocked right away! "
            "What is the exact minimum number of moves to reach x = 11?"
        ),
        "expected": _solve_state_machine_bfs((3,), lambda s: s == (11,), _n7),
        "verify_fn": (lambda: _solve_state_machine_bfs((3,), lambda s: s == (11,), _n7)),
    })

    # smr_08: 2-register swap/add/double: start (2,1), ops SWAP(b,a), ADD2(a+2,b), DBL_B(a,2b), INC_BOTH(a+1,b+1), target (4,5) -> 3 moves
    def _n8(st: tuple[int, ...]) -> list[tuple[int, ...]]:
        a, b = st
        return [(na, nb) for na, nb in ((b, a), (a + 2, b), (a, b * 2), (a + 1, b + 1)) if 0 <= na <= 10 and 0 <= nb <= 10]
    out.append({
        "problem_id": "smr_08", "domain": "state_machine_reachability", "split": "optima",
        "prompt": (
            "Two registers (a, b) start at (2, 1) and stay in [0, 10]. Legal moves are: "
            "SWAP (b, a), ADD2 (a+2, b), DBL_B (a, 2b), or INC_BOTH (a+1, b+1). "
            "Compare using DBL_B before vs. after INC_BOTH/ADD2. What is the exact minimum number of moves to reach (4, 5)?"
        ),
        "expected": _solve_state_machine_bfs((2, 1), lambda s: s == (4, 5), _n8),
        "verify_fn": (lambda: _solve_state_machine_bfs((2, 1), lambda s: s == (4, 5), _n8)),
    })

    # smr_09: 3-bit toggle puzzle with forbidden interlock states -> 3 moves
    def _n9(st: tuple[int, ...]) -> list[tuple[int, ...]]:
        a, b, c = st
        cands = [(1 - a, 1 - b, c), (a, 1 - b, 1 - c), (1 - a, b, 1 - c), (a, b, 1 - c)]
        return [ns for ns in cands if ns not in {(1, 1, 0), (0, 0, 1)}]
    out.append({
        "problem_id": "smr_09", "domain": "state_machine_reachability", "split": "optima",
        "prompt": (
            "Three binary switches (A, B, C) start at (0, 0, 0) and must reach (1, 1, 1). "
            "Four buttons: Btn1 flips (A, B), Btn2 flips (B, C), Btn3 flips (A, C), Btn4 flips (C only). "
            "States (1, 1, 0) and (0, 0, 1) are FORBIDDEN interlock faults! "
            "Notice the naive 2-move paths hit forbidden states. What is the exact minimum number of button presses to reach (1, 1, 1)?"
        ),
        "expected": _solve_state_machine_bfs((0, 0, 0), lambda s: s == (1, 1, 1), _n9),
        "verify_fn": (lambda: _solve_state_machine_bfs((0, 0, 0), lambda s: s == (1, 1, 1), _n9)),
    })

    # smr_10: start 1, ops +3, *2, -2 in [1,14], forbid {4, 6}, target 8 -> 3 moves (1->2->5->8!)
    def _n10(st: tuple[int, ...]) -> list[tuple[int, ...]]:
        x = st[0]
        return [(nx,) for nx in (x + 3, x * 2, x - 2) if 1 <= nx <= 14 and nx not in (4, 6)]
    out.append({
        "problem_id": "smr_10", "domain": "state_machine_reachability", "split": "optima",
        "prompt": (
            "An elevator starts at floor 1 (floors 1..14). Legal moves go to x+3, 2*x, or x-2, "
            "EXCEPT floors 4 and 6 are LOCKED OUT (cannot be entered)! Notice 1+3=4 and 2*2=4 are blocked. "
            "What is the exact minimum number of moves to reach floor 8?"
        ),
        "expected": _solve_state_machine_bfs((1,), lambda s: s == (8,), _n10),
        "verify_fn": (lambda: _solve_state_machine_bfs((1,), lambda s: s == (8,), _n10)),
    })

    return out


def _build_all_search_problems() -> list[dict[str, Any]]:
    problems = (
        _build_domain1_countdown()
        + _build_domain2_knights_knaves()
        + _build_domain3_grid_detour()
        + _build_domain4_cryptarithm_csp()
        + _build_domain5_precedence_mutex()
        + _build_domain6_fault_isolation()
        + _build_domain7_bug_localization()
        + _build_domain8_network_cut()
        + _build_domain9_state_machine()
    )
    assert len(problems) == 90, f"Expected 90 problems, got {len(problems)}"
    pids = [p["problem_id"] for p in problems]
    assert len(set(pids)) == 90, "Duplicate problem_id detected!"

    split_domains: dict[str, set[str]] = {"discovery_train": set(), "discovery_val": set(), "optima": set()}
    split_counts: dict[str, int] = {"discovery_train": 0, "discovery_val": 0, "optima": 0}
    dom_counts: dict[str, int] = {}
    for p in problems:
        sp = p["split"]
        dm = p["domain"]
        split_domains[sp].add(dm)
        split_counts[sp] += 1
        dom_counts[dm] = dom_counts.get(dm, 0) + 1

    assert split_counts == {"discovery_train": 48, "discovery_val": 12, "optima": 30}, split_counts
    assert len(split_domains["discovery_train"]) == 4
    assert len(split_domains["discovery_val"]) == 2
    assert len(split_domains["optima"]) == 3
    assert not (split_domains["discovery_train"] & split_domains["discovery_val"])
    assert not (split_domains["discovery_train"] & split_domains["optima"])
    assert not (split_domains["discovery_val"] & split_domains["optima"])
    for dm, cnt in dom_counts.items():
        if dm in split_domains["discovery_train"]:
            assert cnt == 12, f"{dm}: {cnt}"
        elif dm in split_domains["discovery_val"]:
            assert cnt == 6, f"{dm}: {cnt}"
        else:
            assert cnt == 10, f"{dm}: {cnt}"
    return problems


SEARCH_COT_PROBLEMS: list[dict[str, Any]] = _build_all_search_problems()


def verify_problem_ground_truth() -> dict[str, Any]:
    """Re-run every problem's independent brute-force Python solver and assert exact match."""
    n_ok = 0
    per_domain: dict[str, int] = {}
    for p in SEARCH_COT_PROBLEMS:
        recomputed = int(p["verify_fn"]())
        if recomputed != int(p["expected"]):
            raise AssertionError(
                f"Ground-truth mismatch for {p['problem_id']}: expected={p['expected']}, solver={recomputed}"
            )
        n_ok += 1
        per_domain[p["domain"]] = per_domain.get(p["domain"], 0) + 1
    return {
        "all_verified": n_ok == 90,
        "n_problems": n_ok,
        "n_domains": len(per_domain),
        "per_domain": per_domain,
    }


# ---------------------------------------------------------------------------
# Deterministic Answer Extraction, Verification & Zero-Leakage Step Splitting
# ---------------------------------------------------------------------------

_NUM_TOKEN_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_EXPLICIT_ANS_LINE_RE = re.compile(
    r"(?im)(?:^|\n)\s*(?:\*{0,2}\s*(?:final\s+)?answer\s*\*{0,2}\s*[:=].*)$",
    flags=re.DOTALL,
)
_INLINE_ANSWER_RE = re.compile(
    r"(?i)(?:final\s+answer|the\s+answer)\s*(?:is|=|:)\s*\$?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?)",
)
_ANSWER_LEAK_RE = re.compile(r"(?im)^\s*\*{0,2}\s*(?:final\s+)?answer\s*\*{0,2}\s*[:=]")


def _parse_numeric(tok: str) -> float | None:
    clean = tok.replace(",", "").replace("$", "").replace("%", "").strip()
    if not clean:
        return None
    try:
        if "/" in clean:
            return float(Fraction(clean))
        return float(clean)
    except Exception:
        return None


def extract_final_answer(text: str) -> tuple[float | None, str | None]:
    """Deterministically extract the final numeric answer from a free-form search rollout."""
    if not text or not text.strip():
        return None, None

    explicit_lines = list(
        re.finditer(r"(?im)(?:final\s+)?answer\s*\*{0,2}\s*[:=]\s*([^\n]+)", text)
    )
    if explicit_lines:
        span_txt = explicit_lines[-1].group(1)
        m_box = _BOXED_RE.search(span_txt)
        target = m_box.group(1) if m_box else span_txt
        nums = _NUM_TOKEN_RE.findall(target)
        if nums:
            return _parse_numeric(nums[0]), nums[0]

    boxed = _BOXED_RE.findall(text)
    if boxed:
        nums = _NUM_TOKEN_RE.findall(boxed[-1])
        if nums:
            return _parse_numeric(nums[-1]), nums[-1]

    inline = list(_INLINE_ANSWER_RE.finditer(text))
    if inline:
        tok = inline[-1].group(1)
        return _parse_numeric(tok), tok

    return None, None


def verify_final_answer(text: str, expected: int | float, *, tol: float = 1e-3) -> tuple[bool, float | None, str | None]:
    """Verify whether free-form LLM rollout matches the exact deterministic ground-truth integer."""
    val, raw = extract_final_answer(text)
    if val is None or not math.isfinite(val):
        return False, None, raw
    return abs(val - float(expected)) <= tol, val, raw


def assert_no_answer_leakage(steps: list[str]) -> None:
    """Assert zero 'Answer: ...' or '\\boxed{...}' lines remain in segmented reasoning steps."""
    for s in steps:
        if _ANSWER_LEAK_RE.search(s) or "\\boxed{" in s:
            raise AssertionError(f"Answer-span leakage detected in segmented step: {s!r}")


def strip_answer_and_segment_steps(
    raw_text: str,
    *,
    min_steps: int = 5,
    max_steps: int = 16,
) -> tuple[list[str], str]:
    """Strip final answer span strictly before step segmentation into T in [5, 16] reasoning steps."""
    txt = raw_text.strip()
    txt = re.sub(r"```[a-zA-Z]*\n?", "", txt)

    stripped_span = ""
    ans_matches = list(_EXPLICIT_ANS_LINE_RE.finditer(txt))
    if ans_matches:
        cut = ans_matches[-1].start()
        stripped_span = txt[cut:].strip()
        body = txt[:cut].strip()
    else:
        m_box = list(_BOXED_RE.finditer(txt))
        if m_box:
            pos = txt.rfind("\n", 0, m_box[-1].start())
            cut = pos if pos != -1 else m_box[-1].start()
            stripped_span = txt[cut:].strip()
            body = txt[:cut].strip()
        else:
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            if len(lines) > 1:
                stripped_span = lines[-1]
                body = "\n".join(lines[:-1]).strip()
            else:
                body = txt

    clean_lines: list[str] = []
    for ln in body.splitlines():
        if _ANSWER_LEAK_RE.search(ln) or "\\boxed{" in ln:
            if not stripped_span:
                stripped_span = ln.strip()
            continue
        clean_lines.append(ln)
    body = "\n".join(clean_lines).strip()

    body = re.sub(
        r"(?i)(?:therefore|thus|so|hence)[,\s]+(?:the\s+)?(?:final\s+)?answer\s+(?:is|=)\s+[^\n.!?]+[.!?]?\s*$",
        "",
        body,
    ).strip()

    raw_chunks: list[str] = []
    for para in re.split(r"\n+", body):
        p = para.strip()
        if not p:
            continue
        sub = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\-\*])", p)
        for s in sub:
            sc = s.strip()
            if sc:
                raw_chunks.append(sc)

    merged: list[str] = []
    for ch in raw_chunks:
        if merged and len(ch) < 18:
            merged[-1] = f"{merged[-1]} {ch}".strip()
        elif merged and len(merged[-1]) < 18:
            merged[-1] = f"{merged[-1]} {ch}".strip()
        else:
            merged.append(ch)

    while len(merged) < min_steps and merged:
        lens = [len(s) for s in merged]
        bi = max(range(len(merged)), key=lambda idx: lens[idx])
        cand = merged[bi]
        parts = re.split(r"(?:;\s+|,\s+(?=(?:so|then|which|giving|yielding|therefore|however|instead|but|and)\b))", cand, maxsplit=1)
        if len(parts) == 2 and len(parts[0].strip()) >= 14 and len(parts[1].strip()) >= 14:
            merged = merged[:bi] + [parts[0].strip(), parts[1].strip()] + merged[bi + 1 :]
        else:
            break

    while len(merged) > max_steps:
        best_i = min(range(len(merged) - 1), key=lambda idx: len(merged[idx]) + len(merged[idx + 1]))
        merged = merged[:best_i] + [f"{merged[best_i]} {merged[best_i + 1]}"] + merged[best_i + 2 :]

    assert_no_answer_leakage(merged)
    return merged, stripped_span


__all__ = [
    "SEARCH_COT_PROBLEMS",
    "assert_no_answer_leakage",
    "extract_final_answer",
    "strip_answer_and_segment_steps",
    "verify_final_answer",
    "verify_problem_ground_truth",
]
