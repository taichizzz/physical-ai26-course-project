"""verify: check the recorded dataset against the given spec files; compare: place the runs of rollout logs against the dataset's coverage.

verify: for each spec, a Verification: the dataset and the spec are checked
with the core SHACL rules and those of every registered verifier, then each
verifier's Python step runs (e.g. per-cell counts). The results, with their
findings and derived nodes, are written to findings/ in the store, replacing
the previous ones.

compare: for each spec and each rollout log file given, a Comparison: each
verifier places the log's finished runs against the dataset's coverage; a run
is in distribution when every axis of the spec covers it. With several spec
files (e.g. one per axis), each rollout also gets a combined result: a run is
in distribution overall when every compared spec puts it in distribution.
The log is never ingested: it and the specs are read each time, and only the
result (the runs and the Comparison) is written to findings/<spec>__<rollout>.ttl.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from decimal import Decimal
from pathlib import Path

from rdflib import RDF, XSD, Graph, Literal, URIRef

from .graph import CP, rollout_iri, spec_iri
from . import registry
from .report import MAX_FINDING_LINES, MAX_HINT_LINES, cap
from .store import Store, StoreError, build_spec, drop_spec, load_spec, now, ontology, read_rollout, source_changes, write_graph
from .verifier import AxisCheck, AxisComparison, Finding, Verifier, core_graph, pct, rate, run_shacl


def _report_data(value):
    """Keep RDF graphs out of JSON and preserve the counts in lighting grids."""
    if is_dataclass(value):
        return {f.name: _report_data(getattr(value, f.name)) for f in fields(value) if f.name != "derived"}
    if isinstance(value, dict):
        # asdict reconstructs Counters from (key, value) pairs and counts the pairs.
        return {
            (",".join(map(str, key)) if isinstance(key, tuple) else key): _report_data(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return type(value)(_report_data(item) for item in value)
    if isinstance(value, Decimal):
        return float(value)
    return value


@dataclass
class CheckReport:
    store: str
    spec: str
    spec_path: str = ""
    num_episodes: int = 0
    errors: list[str] = field(default_factory=list)
    violations: list[Finding] = field(default_factory=list)
    warnings: list[Finding] = field(default_factory=list)
    axes: list[AxisCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors and not self.violations

    def to_dict(self) -> dict:
        result = _report_data(self)
        result["passed"] = self.passed
        return result


@dataclass
class RolloutComparison:
    store: str
    spec: str
    rollout: str
    eval_file: str = ""
    seed: int | None = None
    runs: int = 0
    successes: int = 0
    aborted: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[Finding] = field(default_factory=list)
    axes: list[AxisComparison] = field(default_factory=list)
    runs_in_distribution: int = 0
    successes_in_distribution: int = 0
    statuses: dict[int, str] = field(default_factory=dict, repr=False)
    inside_runs: list[int] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors

    @property
    def fully_covered(self) -> bool:
        return self.passed and self.runs > 0 and self.runs_in_distribution == self.runs

    def hint_lines(self) -> list[str]:
        return [line for axis in self.axes for line in axis.hint_lines()]

    def hints(self) -> list[Finding]:
        return [Finding("Info", line.strip(), [], axis.axis) for axis in self.axes for line in axis.hint_lines() if line.strip()]

    def to_dict(self) -> dict:
        result = _report_data(self)
        result.pop("statuses")
        result.update(passed=self.passed, fully_covered=self.fully_covered, hints=self.hint_lines())
        return result


@dataclass
class CombinedComparison:
    """One rollout against all compared specs together: a run is in distribution
    overall when every spec in ``specs`` puts it in distribution."""

    rollout: str
    specs: list[str] = field(default_factory=list)
    axes: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    runs: int = 0
    successes: int = 0
    runs_in_distribution: int = 0
    successes_in_distribution: int = 0
    inside_runs: list[int] = field(default_factory=list)

    @property
    def fully_covered(self) -> bool:
        return self.runs > 0 and self.runs_in_distribution == self.runs and not self.skipped

    def to_dict(self) -> dict:
        return {**asdict(self), "fully_covered": self.fully_covered}


def combine_comparisons(comparisons: list[RolloutComparison], rejected_specs: list[str] = ()) -> list[CombinedComparison]:
    """Per rollout, intersect the in-distribution runs of every spec compared without errors.

    Only rollouts compared against two or more specs (counting ``rejected_specs``,
    which were not compared at all) get a combined result; specs that could not
    be compared are listed as skipped."""
    combined = []
    for rollout in dict.fromkeys(c.rollout for c in comparisons):
        group = [c for c in comparisons if c.rollout == rollout]
        if len(group) + len(rejected_specs) < 2:
            continue
        ok = [c for c in group if c.passed and c.axes]
        skipped = [c.spec for c in group if c not in ok] + list(rejected_specs)
        result = CombinedComparison(rollout, [c.spec for c in ok], skipped=skipped)
        result.axes = list(dict.fromkeys(a.axis for c in ok for a in c.axes))
        if ok:
            statuses = ok[0].statuses
            finished = [i for i, s in statuses.items() if s != "aborted"]
            inside = sorted(i for i in finished if all(i in c.inside_runs for c in ok))
            result.runs = len(finished)
            result.successes = sum(statuses[i] == "succeeded" for i in finished)
            result.inside_runs = inside
            result.runs_in_distribution = len(inside)
            result.successes_in_distribution = sum(statuses[i] == "succeeded" for i in inside)
        combined.append(result)
    return combined


@dataclass
class VerifyResult:
    checks: list[CheckReport] = field(default_factory=list)
    comparisons: list[RolloutComparison] = field(default_factory=list)
    combined: list[CombinedComparison] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks) and all(c.passed for c in self.comparisons)

    def warnings(self) -> bool:
        return any(c.warnings for c in self.checks) or any(c.warnings for c in self.comparisons)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
            "comparisons": [c.to_dict() for c in self.comparisons],
            "combined": [c.to_dict() for c in self.combined],
        }


def verify_store(
    store: Store,
    specs: list[str | Path],
    extra_shapes: list[str | Path] | None = None,
    write: bool = True,
) -> VerifyResult:
    """Verify the dataset against the spec files ``specs``.

    Each spec file is checked and put into the store under its file name
    (without .ttl); a spec with problems (TODO left, wrong value types, ...)
    gets them as errors and is not checked. Specs from an earlier verify that
    are not in ``specs`` are dropped with their findings, so the store holds
    exactly the specs of the last verify.
    """
    result = VerifyResult()
    names = _spec_names(store, specs, result)
    if names is None:
        return result
    paths = [Path(p) for p in specs]

    loaded = []
    for path, name in zip(paths, names):
        try:
            load_spec(store, path, name)
            loaded.append(name)
        except StoreError as exc:
            drop_spec(store, name)
            result.checks.append(_rejected(store, name, path, exc))
    if write:
        for stale in set(store.spec_names()) - set(names):
            drop_spec(store, stale)

    for name in loaded:
        report, graph = check_spec(store, name, extra_shapes)
        result.checks.append(report)
        if write:
            write_graph(graph, store.check_file(name))
    result.checks.sort(key=lambda c: names.index(c.spec) if c.spec in names else -1)
    return result


def compare_store(store: Store, specs: list[str | Path], rollout_logs: list[str | Path], write: bool = True) -> VerifyResult:
    """Compare the rollout logs ``rollout_logs`` with the dataset's coverage under the spec files ``specs``.

    Each spec file and each log is read for this call only, so a log that is
    still being written, or an old one, never leaks into another comparison.
    With ``write``, each comparison and the runs it judged go to
    findings/<spec>__<rollout>.ttl (replacing the earlier file of that name); the
    log itself is not ingested. A spec with problems, or a log that cannot be
    read, is reported as an error and left out.
    """
    result = VerifyResult()
    names = _spec_names(store, specs, result)
    if names is None:
        return result
    if not rollout_logs:
        result.checks.append(CheckReport(str(store.root), "", errors=["No rollout log given; pass --rollout-log outputs/rollout/<timestamp>.jsonl"]))
        return result
    rollouts = []
    for path in rollout_logs:
        try:
            rollouts.append(read_rollout(store, path))
        except StoreError as exc:
            result.checks.append(CheckReport(str(store.root), "", str(path), errors=list(exc.errors)))
    loaded = []
    for path, name in zip((Path(p) for p in specs), names):
        try:
            loaded.append((name, *build_spec(store, path, name)[:2]))
        except StoreError as exc:
            result.checks.append(_rejected(store, name, path, exc))
    for name, node, spec_graph in loaded:
        for rollout_graph, rollout_name in rollouts:
            comparison, graph = compare_rollout(store, name, spec_graph, rollout_graph, rollout_name)
            result.comparisons.append(comparison)
            if write:
                write_graph(graph + rollout_graph, store.comparison_file(name, rollout_name))
    result.combined = combine_comparisons(result.comparisons, [n for n in names if n not in {name for name, *_ in loaded}])
    return result


def _spec_names(store: Store, specs: list[str | Path], result: VerifyResult) -> list[str] | None:
    """The spec names (file names without .ttl), or None with the reason in ``result`` when no usable list was given."""
    if not specs:
        result.checks.append(CheckReport(str(store.root), "", errors=["No spec given; run with --spec <your spec>.ttl"]))
        return None
    names = [Path(p).stem for p in specs]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        result.checks.append(
            CheckReport(str(store.root), "", errors=[f"Two spec files are both named '{n}.ttl'; give each spec its own file name" for n in duplicates])
        )
        return None
    return names


def _rejected(store: Store, name: str, path: Path, exc: StoreError) -> CheckReport:
    episodes = len(set(store.load(store.dataset_file).objects(store.dataset, CP.hasEpisode)))
    return CheckReport(str(store.root), name, str(path), episodes, errors=list(exc.errors))


def _spec_verifiers(graph: Graph, spec: URIRef) -> list[Verifier]:
    verifiers: list[Verifier] = []
    for axis in graph.objects(spec, CP.declaresAxis):
        for axis_class in graph.objects(axis, RDF.type):
            verifier = registry.verifier_for(axis_class)
            if verifier is not None and verifier not in verifiers:
                verifiers.append(verifier)
    return sorted(verifiers, key=registry.VERIFIERS.index)  # registry order, whatever the graph's iteration order


# ---- Dataset vs spec --------------------------------------------------------------------


def check_spec(store: Store, name: str, extra_shapes: list[str | Path] | None = None) -> tuple[CheckReport, Graph]:
    dataset, spec = store.dataset, spec_iri(store.dataset, name)
    graph = store.load(store.dataset_file, store.spec_file(name))
    report = CheckReport(str(store.root), name, str(graph.value(spec, CP.sourcePath) or ""))
    report.num_episodes = len(set(graph.objects(dataset, CP.hasEpisode)))
    verifiers = _spec_verifiers(graph, spec)
    report.errors += source_changes(graph, dataset, "dataset") + source_changes(graph, spec, "spec")

    if not report.errors:
        for verifier in verifiers:
            report.errors += verifier.dataset_errors(graph, dataset)
        shapes = {"core": core_graph("shapes", "dataset.ttl")}
        shapes.update({v.name: v.shapes() for v in verifiers})
        for i, path in enumerate(extra_shapes or []):
            try:
                shapes[f"extra:{Path(path).name}" if i == 0 else f"extra:{Path(path).name}:{i}"] = Graph().parse(Path(path), format="turtle")
            except Exception as exc:
                report.errors.append(f"Extra shapes file {path} could not be loaded: {exc}")
        if not any(e.startswith("Extra shapes file") for e in report.errors):
            for finding in run_shacl(graph, shapes, ontology()):
                (report.violations if finding.severity == "Violation" else report.warnings).append(finding)
            for verifier in verifiers:
                axis = verifier.check(graph, dataset)
                if axis is not None:
                    report.axes.append(axis)
                    for finding in axis.findings:
                        (report.violations if finding.severity == "Violation" else report.warnings).append(finding)

    out = Graph()
    out.bind("cp", CP)
    node = URIRef(f"{spec}/verification")
    out.add((node, RDF.type, CP.Verification))
    out.add((node, CP.ofSpec, spec))
    out.add((node, CP.onDataset, dataset))
    out.add((node, CP.verifiedAt, now()))
    out.add((node, CP.passed, Literal(report.passed)))
    _add_findings(out, node, [Finding("Error", e) for e in report.errors] + report.violations + report.warnings)
    for axis in report.axes:
        out += axis.derived
    return report, out


# ---- Rollout vs dataset coverage --------------------------------------------------------


def compare_rollout(store: Store, name: str, spec_graph: Graph, rollout_graph: Graph, rollout_name: str) -> tuple[RolloutComparison, Graph]:
    dataset, spec = store.dataset, spec_iri(store.dataset, name)
    rollout = rollout_iri(dataset, rollout_name)
    result = RolloutComparison(str(store.root), name, rollout_name)
    node = URIRef(f"{rollout}/comparison/{name}")
    out = Graph()
    out.bind("cp", CP)
    out.add((node, RDF.type, CP.Comparison))
    out.add((node, CP.ofSpec, spec))
    out.add((node, CP.ofRollout, rollout))
    out.add((node, CP.verifiedAt, now()))

    graph = store.load(store.dataset_file)
    graph += spec_graph
    graph += rollout_graph
    statuses = {int(graph.value(r, CP["index"])): str(graph.value(r, CP.status)) for r in graph.objects(rollout, CP.hasRun)}
    result.statuses = statuses
    result.eval_file = str(graph.value(rollout, CP.evalFile) or "")
    seed = graph.value(rollout, CP.seed)
    result.seed = None if seed is None else int(seed)
    result.runs = sum(s != "aborted" for s in statuses.values())
    result.successes = sum(s == "succeeded" for s in statuses.values())
    result.aborted = len(statuses) - result.runs
    if not result.runs:
        result.errors.append(f"Rollout '{rollout_name}' has no finished run (all aborted or none run)")
    result.errors += source_changes(graph, dataset, "dataset") + source_changes(graph, spec, "spec")
    _check_training_dataset(graph, rollout, dataset, result)

    verifiers = _spec_verifiers(graph, spec)
    if not result.errors:
        shapes = {"core": core_graph("shapes", "rollout.ttl")}
        shapes.update({v.name: v.rollout_shapes() for v in verifiers})
        for finding in run_shacl(graph, shapes, ontology(), path_prefix=False):
            if finding.severity == "Violation":
                result.errors.append(finding.message)
            else:
                result.warnings.append(finding)
    if not result.errors:
        for verifier in verifiers:
            axis = verifier.compare(graph, rollout, dataset, node)
            if axis is None:
                result.warnings.append(
                    Finding("Info", f"Axis '{verifier.name}' has no rollout comparison; it does not decide which runs are in distribution", [], verifier.name)
                )
                continue
            result.errors += axis.errors
            result.warnings += axis.findings
            result.axes.append(axis)
            out += axis.derived
    if not result.errors:
        finished = [i for i, s in statuses.items() if s != "aborted"]
        inside = [i for i in finished if all(axis.run_covered.get(i, False) for axis in result.axes)]
        result.inside_runs = sorted(inside)
        result.runs_in_distribution = len(inside)
        result.successes_in_distribution = sum(statuses[i] == "succeeded" for i in inside)
        for i in sorted(inside):
            out.add((node, CP.inDistributionRun, URIRef(f"{rollout}/run/{i}")))
        out.add((node, CP.runsInDistribution, Literal(len(inside), datatype=XSD.nonNegativeInteger)))
    _add_findings(out, node, [Finding("Error", e) for e in result.errors] + result.warnings + result.hints())
    return result, out


def _check_training_dataset(graph: Graph, rollout: URIRef, dataset: URIRef, result: RolloutComparison) -> None:
    """Warn when the checkpoint was trained on a different dataset than the store's."""
    repo_id, source = graph.value(rollout, CP.trainedOnRepo), graph.value(dataset, CP.sourcePath)
    if repo_id is None or source is None:
        return
    parts = Path(str(repo_id)).parts
    if Path(str(source)).parts[-len(parts):] != parts:
        result.warnings.append(
            Finding(
                "Warning",
                f"The rollout's checkpoint was trained on '{repo_id}', not on {source}; "
                "the comparison describes a dataset the policy did not learn from",
                [str(graph.value(rollout, CP.checkpoint) or rollout)],
            )
        )


def _add_findings(graph: Graph, owner: URIRef, findings: list[Finding]) -> None:
    for n, finding in enumerate(findings):
        node = URIRef(f"{owner}/finding/{n}")
        graph.add((owner, CP.hasFinding, node))
        graph.add((node, RDF.type, CP.Finding))
        graph.add((node, CP.severity, Literal(finding.severity)))
        graph.add((node, CP.message, Literal(finding.message)))
        graph.add((node, CP.verifier, Literal(finding.verifier)))
        for focus in finding.focus_nodes:
            if focus.startswith(("http://", "https://", "urn:")):
                graph.add((node, CP.focusNode, URIRef(focus)))
            else:
                graph.add((node, CP.focus, Literal(focus)))


# ---- Reports ----------------------------------------------------------------------------


def format_check(report: CheckReport, max_nodes: int = 3) -> str:
    lines = [
        f"Store   : {report.store}",
        f"Spec    : {report.spec}" + (f"  ({report.spec_path})" if report.spec_path else ""),
        f"Episodes: {report.num_episodes}",
        "",
    ]
    for axis in report.axes:
        lines += axis.lines()
    lines += cap([f"ERROR     {error}" for error in report.errors], MAX_FINDING_LINES, "ERROR lines")
    for kind, findings in (("VIOLATION", report.violations), ("WARNING", report.warnings)):
        by_verifier: dict[str, list[str]] = {}
        for f in findings:
            nodes = ", ".join(_short_node(n) for n in f.focus_nodes[:max_nodes])
            more = f" (+{f.count - max_nodes} more)" if f.count > max_nodes else ""
            by_verifier.setdefault(f.verifier, []).append(f"{kind:<9} {f.message}  [{nodes}{more}]")
        for texts in by_verifier.values():
            lines += cap(texts, MAX_FINDING_LINES, f"{kind} lines")
    lines.append("")
    lines.append("RESULT: coverage spec met" if report.passed else "RESULT: coverage spec NOT met")
    return "\n".join(lines)


def format_comparison(result: RolloutComparison, hints: bool = True, max_nodes: int = 3) -> str:
    lines = [
        f"Store   : {result.store}",
        f"Spec    : {result.spec}",
        f"Rollout : {result.rollout}" + (f"  ({result.eval_file}, seed {result.seed})" if result.eval_file else ""),
    ]
    aborted = f", {result.aborted} aborted (not counted)" if result.aborted else ""
    lines += [f"Runs    : {result.runs} finished, {result.successes} succeeded{aborted}", ""]
    for axis in result.axes:
        lines += axis.lines()
    if result.axes and result.runs and result.passed:
        out = result.runs - result.runs_in_distribution
        lines.append(
            f"In distribution (covered on every axis: {', '.join(a.axis for a in result.axes)}): "
            f"{result.runs_in_distribution}/{result.runs} runs ({pct(result.runs_in_distribution, result.runs)})"
        )
        lines.append(
            f"  success {rate(result.successes_in_distribution, result.runs_in_distribution)} in distribution vs "
            f"{rate(result.successes - result.successes_in_distribution, out)} outside"
        )
        lines.append("")
    if hints:
        lines += cap(result.hint_lines(), MAX_HINT_LINES, "hint lines")
    lines += cap([f"ERROR     {error}" for error in result.errors], MAX_FINDING_LINES, "ERROR lines")
    for f in result.warnings:
        nodes = ", ".join(_short_node(n) for n in f.focus_nodes[:max_nodes])
        more = f" (+{f.count - max_nodes} more)" if f.count > max_nodes else ""
        lines.append(f"{f.severity.upper():<9} {f.message}" + (f"  [{nodes}{more}]" if f.focus_nodes else ""))
    lines.append("")
    if not result.passed:
        lines.append("RESULT: comparison could not be made")
    elif result.fully_covered:
        lines.append("RESULT: the dataset covers every rollout run")
    else:
        lines.append("RESULT: the dataset does NOT cover every rollout run; see above")
    return "\n".join(lines)


def format_combined(result: CombinedComparison) -> str:
    lines = [
        "COMBINED (all spec files together)",
        f"Rollout : {result.rollout}",
        f"Specs   : {', '.join(result.specs) or 'none'}",
        "",
    ]
    if result.skipped:
        lines.append(
            f"NOTE      Not combined (comparison failed or has no axis): {', '.join(result.skipped)}; "
            "fix those specs to get a verdict over every axis"
        )
    if result.specs and result.runs:
        out = result.runs - result.runs_in_distribution
        lines.append(
            f"In distribution on every axis ({', '.join(result.axes)}): "
            f"{result.runs_in_distribution}/{result.runs} runs ({pct(result.runs_in_distribution, result.runs)})"
        )
        lines.append(
            f"  success {rate(result.successes_in_distribution, result.runs_in_distribution)} in distribution vs "
            f"{rate(result.successes - result.successes_in_distribution, out)} outside"
        )
    lines.append("")
    if not result.specs:
        lines.append("RESULT: no spec could be compared; nothing to combine")
    elif result.fully_covered:
        lines.append("RESULT: the dataset covers every rollout run on every axis")
    else:
        lines.append("RESULT: the dataset does NOT cover every rollout run on every axis" + (" given" if result.skipped else ""))
    return "\n".join(lines)


def _short_node(uri: str) -> str:
    """'http://taica.course/cp/data/ds/episode/3/object/cup' -> 'episode/3/object/cup'; spec nodes -> 'spec/<name>/...'."""
    prefix = "http://taica.course/cp/data/"
    if uri.startswith(prefix):
        return uri[len(prefix):].split("/", 1)[-1]
    return uri.rsplit("#", 1)[-1]
