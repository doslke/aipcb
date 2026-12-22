"""From a request in plain language to a reviewed board."""
from __future__ import annotations

import json
from pathlib import Path

from .design.run import Outcome, design
from .layout import run as board
from .llm.architect import Plan, plan
from .llm.client import Client, Config, LLMError
from .review import review as rv
from .select.engine import Costs


def run_ask(a) -> int:
    text = Path(a.request[1:]).read_text(encoding="utf-8") if a.request.startswith("@") else a.request
    cfg = Config(main=a.main, review=a.review_model, limit_cny=a.limit, mode=a.mode)
    client = Client(cfg)
    try:
        return _run(a, text.strip(), client)
    except LLMError as e:
        print(f"FAIL  {e}")
        return 1
    finally:
        print(client.summary())


def _show(p: Plan) -> None:
    for r in p.rounds:
        print(f"attempt {r['round']}: " + (f"{len(r['problems'])} faults sent back" if r["problems"] else "passes every rule"))
        for x in r["problems"]:
            print(f"        {x[:220]}")


def _run(a, text: str, client: Client) -> int:
    costs = Costs(usd_cny=a.usd_cny)
    p = plan(client, text, costs)
    _show(p)
    if p.status == "impossible":
        print(f"STOP  cannot be done with the available blocks: {p.message}")
        return 2
    if p.status == "questions":
        print("STOP  please answer these and ask again with the answers included:")
        for q in p.draft.questions:
            print(f"  ? {q}")
        return 2
    if p.status != "ok":
        print(f"FAIL  no valid design after {len(p.rounds)} attempts: {p.message}")
        return 1
    folder = a.out or Path("runs") / p.spec.name
    client.cfg.log = folder / "model_calls.jsonl"
    client.cfg.log.unlink(missing_ok=True)
    stop: list[str] = []
    for revision in (0, 1):
        res = _design(p, text, folder)
        if not res.ok:
            print(f"FAIL  {res.gate_error or 'no chip combination passes the rules'}")
            return 1
        if a.stop_after == "plan" or a.no_review:
            break
        r = _review(client, res, folder, "review_circuit", rv.TOPICS)
        stop = [i.claim.title for i in r.blocking] + ([f"review incomplete ({x})" for x in r.problems])
        if not r.blocking or revision or a.accept_review:
            break
        print("revising the design because of the review")
        p2 = plan(client, text, costs, rounds=3, before=p.draft, faults=[f"{i.claim.title}: {i.claim.mechanism} Suggested: {i.claim.fix}" for i in r.blocking])
        _show(p2)
        if p2.status != "ok":
            print(f"the design could not be revised: {p2.message}")
            break
        p = p2
    if a.stop_after in ("plan", "schematic"):
        print(f"PASS  schematic in {folder.resolve()}")
        return 0
    if stop and not a.accept_review:
        print("STOP  the circuit review found something that must be settled first (see review_circuit.md):")
        for s in stop:
            print(f"  ! {s}")
        return 1

    made = board.layout(res.best, folder, log=print)
    if not made.best:
        board.report(res.best, made, board.finish(res.best, made, folder), folder)
        print("FAIL  no candidate board passed; see layout.md")
        return 1
    steps, why = board.improve(res.best, made, None if a.no_model_tuning else client)
    print(f"tuning: cost {made.best.score['cost_before_tuning']} -> {made.best.score['cost']}, "
          + ", ".join(f"{s} kept {sum(x.kept for x in steps if x.source == s)} of {sum(x.source == s for x in steps)}" for s in dict.fromkeys(x.source for x in steps)) + (f"; {why}" if why else ""))

    def approve(run) -> list[str]:
        if a.no_review:
            return []
        from . import kicad
        from .layout.rules import Layout
        b = board.electrical(res.best)
        l = Layout(b, kicad.worker("dump", {"pcb": str(run.pcb)}, run.work), *made.best.size)
        r = _review(client, res, folder, "review_board", rv.LAYOUT_TOPICS, "LAYOUT\n" + rv.layout_text(l))
        return [] if a.accept_review else [i.claim.title for i in r.blocking] + [f"review incomplete ({x})" for x in r.problems]

    run = board.finish(res.best, made, folder, approve)
    board.report(res.best, made, run, folder, steps, why)
    if made.gate_error:
        print(f"STOP  board made, production files withheld. {made.gate_error}")
    else:
        print(f"PASS  {folder.resolve()}")
        if a.accept_review:
            (folder / "production" / "REVIEW_OVERRIDDEN.txt").write_text("Exported with --accept-review. Read review_circuit.md and review_board.md.\n", encoding="utf-8")
    return 0 if made.ok else 1


def _design(p: Plan, text: str, folder: Path) -> Outcome:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "design_input.json").write_text(p.spec.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
    md = ["# How the request was understood", "", "> " + text.replace("\n", "\n> "), "", "## Taken from your words", ""] + [f"- {q.field}: \"{q.quote}\"" for q in p.draft.evidence]
    md += ["", "## Decided for you. Please check", ""] + ([f"- {x}" for x in p.draft.assumptions] or ["- nothing"])
    md += ["", "## Blocks", ""] + [f"- **{b.id}** ({b.module}): {b.why}" for b in p.draft.blocks]
    (folder / "request.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    res = design(p.spec, folder)
    if res.best:
        print(f"circuit: {', '.join(res.best.choice.values()) or 'one combination'}, parts ¥{res.best.cost:.2f} per board")
    for x in p.draft.assumptions:
        print(f"  assumed: {x}")
    for x in res.remarks():
        print(f"  warning: {x}")
    return res


def _review(client: Client, res: Outcome, folder: Path, name: str, topics: dict, extra: str = "") -> rv.Review:
    r = rv.review(client, board.electrical(res.best), topics, extra)
    rv.write(r, folder, name)
    n = lambda s: sum(i.status == s for i in r.items)
    print(f"{name}: {n('confirmed')} confirmed, {n('unproven')} for a person to check, {n('rejected')} rejected" + (f", INCOMPLETE: {len(r.problems)} parts failed" if r.problems else ""))
    for i in r.items:
        if i.status != "rejected":
            print(f"  {i.status}: {i.claim.title} ({i.claim.severity})")
    return r
