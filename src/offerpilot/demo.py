"""Key-free demo: synthetic profile, synthetic postings, pre-recorded outputs.

`offerpilot demo` seeds a throwaway SQLite database from `demo/` and serves the
review panel against it. There is no config file, no `profile.yaml`, no API key
and no network call anywhere in this path -- the only thing standing in for the
model is `MockLLM`, which replays fixed outputs stored as fixtures.

The demo runs the *same* graph as a real run. That is the point of it: if the
demo took a shortcut around `run_match_for_version`, what it showed would be a
picture of the pipeline rather than the pipeline.
"""

import json
import os
import pathlib
import tempfile

from offerpilot import prefilter
from offerpilot.brief import ApplicationBrief
from offerpilot.graph import run_match_for_version
from offerpilot.llm import PermanentLLMError
from offerpilot.models import MatchResult, NormalizedJob
from offerpilot.profile import Profile, load_profile
from offerpilot.store import db

# src/offerpilot/demo.py -> src/offerpilot -> src -> repo root.
DEMO_DIR = pathlib.Path(__file__).resolve().parents[2] / "demo"
DEMO_THRESHOLD = 60

# The demo's synthetic employers, so the panel has a name to print rather than
# a bare slug. Kept beside the fixtures they describe.
DEMO_COMPANIES = [
    {"id": "examplecorp", "name": "ExampleCorp"},
    {"id": "samplestartup", "name": "SampleStartup"},
    {"id": "excludedcorp", "name": "ExcludedCorp"},
]

_SCHEMA_BY_NODE = {"match": MatchResult, "brief": ApplicationBrief}


class MockLLM:
    """Replays recorded outputs. Never invents one - an unrecorded job raises.

    Two behaviours here are load-bearing and neither is decoration:

    1. `validate` is **called**, exactly as `LLMClient.structured` calls it.
       Handing the validator to the client is what enforces the grounding
       rule; a mock that accepted `**kwargs` and dropped `validate` would
       disarm the citation check for everything that goes through the demo,
       and a recorded output citing an experience id that does not exist would
       walk into `pending_review` in silence. The demo would then be
       advertising a check the demo does not run.
    2. An unrecorded key raises `KeyError` rather than returning a plausible
       default. That is what makes the prefilter's work visible: `demo-2`
       (below the pay floor) and `demo-5` (excluded company) have no recorded
       output at all, so if the deterministic rules ever stopped dropping them
       first, seeding would fail loudly instead of quietly showing a scored
       job that should never have cost a model call.

    Recorded payloads go through the schema the caller asked for, the same way
    the real client parses a reply, so a typo in the fixture fails here rather
    than becoming a mistyped blob in the database.
    """

    def __init__(self, recorded: dict):
        self.recorded = recorded
        # Set by the caller before each job. `structured` also takes
        # `external_id` directly; this attribute is how `seed_demo_db` gets the
        # id to the mock without threading a demo-only argument through the
        # graph, which would mean the demo no longer ran the real graph.
        self.external_id = None
        self.calls: list[str] = []

    def structured(self, *, node: str, run_id, system: str, user: str,
                   schema=None, validate=None, external_id=None):
        key = f"{node}:{external_id or self.external_id}"
        if key not in self.recorded:
            raise KeyError(
                f"no recorded output for {key}. Demo mode never calls a real "
                f"model, so an unrecorded job cannot be scored.")
        self.calls.append(key)
        model = schema or _SCHEMA_BY_NODE.get(node)
        if model is None:
            raise ValueError(f"no schema to parse a {node!r} reply with")
        result = model.model_validate_json(json.dumps(self.recorded[key]))
        if validate is not None:
            try:
                validate(result)
            except ValueError as e:
                # The real client answers a rejection with a repair turn and
                # only gives up after three of them, raising PermanentLLMError.
                # A recording cannot be repaired -- asking again returns the
                # same bytes -- so the first rejection *is* the third, and this
                # raises what the client would have raised. That matters:
                # `run_match_for_version` maps PermanentLLMError to
                # `permanent_error`, so a bad recorded output lands in the same
                # terminal state a bad real reply would, instead of escaping as
                # a ValueError that no caller catches and killing the seed.
                raise PermanentLLMError(
                    f"recorded {node} output for {key} was rejected: {e}") from e
        return result


def _load(name: str):
    path = DEMO_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Demo fixtures live in the repo's demo/ "
            f"directory; run demo mode from a source checkout.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_demo_profile() -> Profile:
    return load_profile(str(DEMO_DIR / "demo_profile.yaml"))


def seed_demo_db(db_path: str, pipeline_version: str = "v1",
                 extended: bool | None = None) -> tuple[str, Profile]:
    """Collect (from fixtures) -> prefilter -> match -> brief, with no network.

    Everything after the fixture load is the production path: the same
    `prefilter.run_prefilter`, the same `db.set_status` state machine, the same
    compiled graph. Only the two LLM calls are replayed.

    `extended` adds the three postings in `demo/v2_jobs.json`, written to show
    where pipeline v1 and v2 part ways. It defaults to on for v2 and off for
    v1, so the plain `offerpilot demo` is the five-posting demo it always was.
    The recorded answers for the extra postings are the same for both
    versions: what differs is what each pipeline does with them.
    """
    if extended is None:
        extended = pipeline_version != "v1"
    conn = db.connect(db_path)
    db.init_schema(conn)
    profile = load_demo_profile()
    db.upsert_companies(conn, DEMO_COMPANIES)

    jobs = _load("demo_jobs.json")
    recorded = _load("recorded_outputs.json")
    if extended:
        jobs = jobs + _load("v2_jobs.json")
        recorded = {**recorded, **_load("v2_recorded_outputs.json")}
    llm = MockLLM(recorded)
    for raw in jobs:
        job = NormalizedJob(**raw)
        _, vid = db.upsert_job(conn, job)
        if vid is None:                       # unchanged since a previous seed
            continue
        results = prefilter.run_prefilter(job, profile)
        db.record_filter_results(conn, vid, results)
        db.set_status(conn, vid, prefilter.decide(results, pipeline_version))

    for row in db.get_versions_by_status(conn, "ready_for_match"):
        llm.external_id = conn.execute(
            "SELECT j.external_id e FROM jobs j JOIN job_versions jv "
            "ON jv.job_id = j.id WHERE jv.id=?", (row["id"],)).fetchone()["e"]
        # brief_enabled is explicit: the low-level entry point defaults it off,
        # and a demo with no briefs would show an empty half of the panel.
        run_match_for_version(conn, llm, profile, row,
                              threshold=DEMO_THRESHOLD, max_auto_retries=3,
                              brief_enabled=True,
                              pipeline_version=pipeline_version)
    conn.close()
    return db_path, profile


def _why(conn, vid: int, status: str, version: str = "v2") -> str:
    """One line on why a job version ended where it did, from the database."""
    if status == "filtered_out":
        r = conn.execute(
            "SELECT rule, extracted_value FROM filter_results WHERE "
            "job_version_id=? AND outcome='fail' ORDER BY id", (vid,)).fetchone()
        return f"prefilter rule {r['rule']}: \"{r['extracted_value']}\""
    step = conn.execute(
        "SELECT s.node, s.status, s.output_json, s.error FROM run_steps s "
        "JOIN runs r ON r.id = s.run_id WHERE r.job_version_id=? "
        "ORDER BY s.id DESC", (vid,)).fetchall()
    match = next((json.loads(s["output_json"]) for s in step
                  if s["node"] == "match" and s["output_json"]), None)
    if status == "permanent_error":
        err = next((s["error"] for s in step if s["error"]), "") or ""
        if "does not appear in it" in err:
            return "quote check: the quoted sentence is not in the posting"
        return err[:70]
    if match is None:
        return ""
    total = sum(match[k] for k in ("skills_score", "project_score",
                                   "domain_score", "seniority_score",
                                   "preference_score"))
    if status == "eligibility_failed":
        kind = ((match.get("eligibility_conflict_type") if version != "v1"
                 else None) or "eligibility")
        return f"{kind} conflict: \"{match['eligibility_evidence_excerpt']}\""
    if status == "scored_low":
        return f"score {total} is under {DEMO_THRESHOLD}"
    warns = [w["rule"] for w in db.get_soft_warnings(conn, vid)]
    note = f"score {total}"
    if match["eligibility"] == "unknown":
        note += ", eligibility unknown"
    if warns:
        note += ", shown with a warning: " + ", ".join(warns)
    return note


def compare_demo(out=print) -> dict:
    """Run v1 and v2 on the same eight demo postings and print both outcomes.

    Two throwaway databases, one per version, seeded from the same fixtures
    and the same recorded model answers. Returns {external_id: {version:
    status}} so a test can pin the table.
    """
    tmp = tempfile.mkdtemp(prefix="offerpilot-compare-")
    table: dict[str, dict] = {}
    for version in ("v1", "v2"):
        path = os.path.join(tmp, f"{version}.db")
        seed_demo_db(path, pipeline_version=version, extended=True)
        conn = db.connect(path)
        rows = conn.execute(
            "SELECT j.external_id e, jv.id vid, jv.title t, jv.status s "
            "FROM jobs j JOIN job_versions jv ON jv.job_id = j.id "
            "ORDER BY j.external_id").fetchall()
        for r in rows:
            entry = table.setdefault(r["e"], {"title": r["t"]})
            entry[version] = r["s"]
            entry[version + "_why"] = _why(conn, r["vid"], r["s"], version)
        conn.close()
    out("Same 8 synthetic postings, same recorded model answers, two "
        "pipeline versions.\n")
    for ext, e in table.items():
        mark = "  " if e["v1"] == e["v2"] else "->"
        out(f"{mark} {ext}  {e['title']}")
        out(f"     v1: {e['v1']:<19} {e['v1_why']}")
        out(f"     v2: {e['v2']:<19} {e['v2_why']}")
    for version in ("v1", "v2"):
        n = sum(1 for e in table.values() if e[version] == "pending_review")
        out(f"\n{version}: {n} of {len(table)} postings reach the review queue")
    return {k: {"v1": e["v1"], "v2": e["v2"]} for k, e in table.items()}


def run_demo(*, serve_panel: bool = True, host: str = "127.0.0.1",
             port: int = 8000, pipeline_version: str = "v1") -> str:
    tmp = tempfile.mkdtemp(prefix="offerpilot-demo-")
    db_path = os.path.join(tmp, "demo.db")
    _, profile = seed_demo_db(db_path, pipeline_version=pipeline_version)
    print(f"demo database seeded at {db_path}")
    print(f"pipeline {pipeline_version}")
    print("synthetic data only - no API key used, no network calls made")
    if serve_panel:
        from offerpilot.panel import app as panel_app
        # Resolved before the banner: announcing an address the panel then
        # refuses to bind would read as a crash rather than as the refusal.
        host = panel_app.require_loopback(host)
        print(f"review panel on {panel_app.panel_url(host, port)}  "
              f"(ctrl-c to stop)")
        panel_app.serve(db_path, profile, host=host, port=port)
    return db_path
