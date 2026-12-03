"""
Dependency layer classification and report pruning.

Safety scans dependency files that can contain both direct dependencies
(declared by the project itself) and transitive dependencies (pulled in
through ``-r`` references or lock files). This module classifies every
dependency into a :class:`DependencyScope` layer and provides the helpers
used to prune reports without dropping any finding: pruned findings stay in
the full report and are merely re-categorized in the pruned output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from packaging.utils import canonicalize_name


class DependencyScope(str, Enum):
    """The dependency layer a package belongs to."""

    DIRECT = "direct"
    TRANSITIVE = "transitive"


# Human-readable explanations of why a package was classified a given way.
# They are intentionally stable strings so reports and tests can rely on them.
REASON_DIRECT_REQUIREMENTS = "declared directly in the requirements file"
REASON_DIRECT_PYPROJECT = (
    "declared directly in [project.dependencies]/optional-dependencies"
)
REASON_DIRECT_LOCK_ROOT = "declared as a root/top-level package in the lock file"
REASON_DIRECT_ENV_GRAPH = "installed directly; no other installed package requires it"
REASON_TRANSITIVE_REQUIREMENT_FILE = (
    "only reachable through a referenced (-r/--requirement) file"
)
REASON_TRANSITIVE_LOCK = "present in the lock file but not a root/top-level package"
REASON_TRANSITIVE_ENV = "pulled in as a requirement of another installed package"
REASON_UNKNOWN = "dependency layer could not be determined"


@dataclass
class ScopeClassification:
    """Classification result for a single canonical package name."""

    scope: DependencyScope
    reason: str
    sources: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, str]:
        return {
            "scope": self.scope.value,
            "reason": self.reason,
            "sources": list(self.sources),
        }


@dataclass
class ScopeReport:
    """All classifications for one inspected file, keyed by canonical name."""

    classifications: Dict[str, ScopeClassification]
    direct_count: int = 0
    transitive_count: int = 0

    def get(self, package_name: str) -> Optional[ScopeClassification]:
        return self.classifications.get(canonicalize_name(package_name))

    def scope_of(self, package_name: str) -> DependencyScope:
        classification = self.get(package_name)
        return classification.scope if classification else DependencyScope.TRANSITIVE

    def as_dict(self) -> Dict[str, Dict[str, str]]:
        return {
            name: classification.as_dict()
            for name, classification in sorted(self.classifications.items())
        }


def _names(dependencies: Iterable[object], attr: str = "name") -> Set[str]:
    return {
        canonicalize_name(getattr(dependency, attr))
        for dependency in dependencies
        if getattr(dependency, attr, None)
    }


def lock_root_packages(
    file_type: Optional[str], content: str, path: Optional[str]
) -> Tuple[Set[str], Dict[str, List[str]]]:
    """
    Determine the root (direct) packages of a lock file from its native
    structure.

    dparse flattens every locked package into ``dependencies`` without
    keeping the direct/transitive distinction, so the lock file is parsed
    again here. A package is a root package when no other locked package
    declares it as a dependency.

    Returns a tuple of the canonical root package names and a mapping of
    canonical package name to the canonical names of its parents (empty for
    roots).
    """
    edges: Dict[str, Set[str]] = {}
    all_names: Set[str] = set()

    path_suffix = str(path) if path else ""

    if file_type == "poetry.lock" or path_suffix.endswith("poetry.lock"):
        try:
            import tomllib

            data = tomllib.loads(content)
            packages = data.get("package", [])
            for package in packages:
                name = canonicalize_name(package.get("name", ""))
                if not name:
                    continue
                all_names.add(name)
                required = {
                    canonicalize_name(dep_name)
                    for dep_name in package.get("dependencies", {}).keys()
                }
                edges.setdefault(name, set()).update(required)
        except Exception:
            return set(), {}

    elif file_type == "Pipfile.lock" or path_suffix.endswith("Pipfile.lock"):
        import json

        try:
            data = json.loads(content)
        except Exception:
            return set(), {}

        for section in ("default", "develop"):
            for name, meta in data.get(section, {}).items():
                canonical = canonicalize_name(name)
                all_names.add(canonical)
                required = {
                    canonicalize_name(dep_name)
                    for dep_name in (meta.get("dependencies") or {}).keys()
                }
                edges.setdefault(canonical, set()).update(required)
    else:
        return set(), {}

    parents: Dict[str, Set[str]] = {}
    for name, required in edges.items():
        for child in required:
            parents.setdefault(child, set()).add(name)

    roots = {name for name in all_names if name not in parents}
    parent_sources = {
        name: sorted(parent_names) for name, parent_names in parents.items()
    }
    return roots, parent_sources


def classify_dependency_file(
    dependency_file: object,
    all_dependencies: Iterable[object],
    *,
    is_lock_file: bool,
    is_pyproject: bool = False,
    reverse_dependencies: Optional[Dict[str, Set[str]]] = None,
    lock_root_names: Optional[Set[str]] = None,
    lock_parents: Optional[Dict[str, Set[str]]] = None,
) -> ScopeReport:
    """
    Classify the dependencies parsed from a single file.

    Args:
        dependency_file: A parsed ``dparse`` ``DependencyFile``. Its
            ``dependencies`` attribute holds the direct entries and
            ``resolved_files`` holds recursively referenced files.
        all_dependencies: Every dependency considered in the scan (the
            flattened ``resolved_dependencies`` for requirement files).
        is_lock_file: Whether the file is a lock file (poetry/Pipenv lock).
            Lock files list the full resolved set; packages that dparse marks
            as root entries are treated as direct.
        is_pyproject: Whether the source is a ``pyproject.toml`` manifest,
            whose entries are always direct declarations.
        reverse_dependencies: For virtual environments, a mapping of
            canonical package name to the set of canonical packages that
            require it. Packages appearing as a requirement are direct.
        lock_root_names: Canonical names of root packages for lock files.
        lock_parents: For lock files, mapping of package to its parents.

    Returns:
        ScopeReport with one classification per canonical package name.
    """
    reverse_dependencies = reverse_dependencies or {}
    lock_root_names = lock_root_names or set()
    lock_parents = lock_parents or {}

    direct_names: Set[str] = set()
    transitive_names: Set[str] = set()
    sources: Dict[str, List[str]] = {}

    def remember(names: Set[str], dependency: object) -> None:
        name = canonicalize_name(dependency.name)
        line = getattr(dependency, "line", None)
        source = line.strip() if isinstance(line, str) and line.strip() else name
        sources.setdefault(name, [])
        if source not in sources[name]:
            sources[name].append(source)
        names.add(name)

    if is_pyproject:
        for dependency in getattr(dependency_file, "dependencies", []) or []:
            remember(direct_names, dependency)
        direct_reason = REASON_DIRECT_PYPROJECT
        transitive_reason = REASON_UNKNOWN
    elif is_lock_file:
        if lock_root_names:
            direct_names.update(lock_root_names)
            for dependency in getattr(dependency_file, "dependencies", []) or []:
                name = canonicalize_name(dependency.name)
                if name in lock_root_names:
                    remember(direct_names, dependency)
                else:
                    sources.setdefault(name, [])
                    parent_line = ", ".join(sorted(lock_parents.get(name, [])))
                    source = f"required by {parent_line}" if parent_line else name
                    if source not in sources[name]:
                        sources[name].append(source)
                    transitive_names.add(name)
        else:
            # Fallback when the native lock structure cannot be parsed:
            # dparse entries are treated as direct declarations.
            for dependency in getattr(dependency_file, "dependencies", []) or []:
                remember(direct_names, dependency)
        direct_reason = REASON_DIRECT_LOCK_ROOT
        transitive_reason = REASON_TRANSITIVE_LOCK
    else:
        # Plain requirements-style files: entries in the file itself are
        # direct; entries only reachable through referenced files are
        # transitive.
        for dependency in getattr(dependency_file, "dependencies", []) or []:
            remember(direct_names, dependency)

        for resolved_file in getattr(dependency_file, "resolved_files", []) or []:
            nested = getattr(resolved_file, "resolved_dependencies", None)
            if nested is None:
                continue
            for dependency in nested:
                remember(transitive_names, dependency)
        direct_reason = REASON_DIRECT_REQUIREMENTS
        transitive_reason = REASON_TRANSITIVE_REQUIREMENT_FILE

    classifications: Dict[str, ScopeClassification] = {}

    all_names = _names(all_dependencies)

    if reverse_dependencies:
        # Virtual-environment classification driven by installed metadata.
        for name in sorted(all_names):
            parents = reverse_dependencies.get(name, set())
            if not parents:
                classifications[name] = ScopeClassification(
                    scope=DependencyScope.DIRECT,
                    reason=REASON_DIRECT_ENV_GRAPH,
                    sources=sources.get(name, [name]),
                )
            else:
                classifications[name] = ScopeClassification(
                    scope=DependencyScope.TRANSITIVE,
                    reason=REASON_TRANSITIVE_ENV,
                    sources=[f"required by {parent}" for parent in sorted(parents)],
                )
    else:
        for name in sorted(all_names):
            if name in direct_names:
                classifications[name] = ScopeClassification(
                    scope=DependencyScope.DIRECT,
                    reason=direct_reason,
                    sources=sources.get(name, [name]),
                )
            elif name in transitive_names:
                classifications[name] = ScopeClassification(
                    scope=DependencyScope.TRANSITIVE,
                    reason=transitive_reason,
                    sources=sources.get(name, [name]),
                )
            else:
                # Lock files include the full resolved tree in dependencies;
                # anything not declared as a root entry is transitive.
                fallback_scope = (
                    DependencyScope.TRANSITIVE
                    if is_lock_file
                    else DependencyScope.DIRECT
                )
                fallback_reason = transitive_reason if is_lock_file else direct_reason
                classifications[name] = ScopeClassification(
                    scope=fallback_scope,
                    reason=fallback_reason,
                    sources=sources.get(name, [name]),
                )

    report = ScopeReport(classifications=classifications)
    report.direct_count = sum(
        1 for item in classifications.values() if item.scope is DependencyScope.DIRECT
    )
    report.transitive_count = len(classifications) - report.direct_count
    return report


def build_env_reverse_dependencies(
    site_packages_path,
) -> Dict[str, Set[str]]:
    """
    Build a ``dependency -> set(of packages requiring it)`` mapping from the
    METADATA files of an installed virtual environment.
    """
    import email
    from pathlib import Path

    reverse: Dict[str, Set[str]] = {}
    site_packages_path = Path(site_packages_path)

    distributions: List[Tuple[str, email.message.Message]] = []
    for metadata_path in site_packages_path.glob("*/METADATA"):
        if not metadata_path.is_file():
            continue
        try:
            message = email.message_from_string(
                metadata_path.read_text(encoding="utf-8", errors="replace")
            )
        except OSError:
            continue
        dist_name = message.get("Name")
        if dist_name:
            distributions.append((canonicalize_name(dist_name), message))

    for dist_name, message in distributions:
        requires_dist = message.get_all("Requires-Dist") or []
        for requirement in requires_dist:
            required_name = requirement.split(";", 1)[0].strip()
            if not required_name:
                continue
            try:
                from packaging.requirements import Requirement

                canonical = canonicalize_name(Requirement(required_name).name)
            except Exception:
                canonical = canonicalize_name(
                    required_name.split()[0].strip("()<>!=~[]")
                )
            reverse.setdefault(canonical, set()).add(dist_name)

    return reverse


def parse_scope(value: Optional[str]) -> Optional[DependencyScope]:
    """Parse a ``--dependency-scope`` CLI value into an enum member."""
    from safety.errors import SafetyError

    if value is None:
        return None
    if str(value).strip().lower() == "all":
        return None
    try:
        return DependencyScope(str(value).strip().lower())
    except ValueError as exc:
        valid = ", ".join(member.value for member in DependencyScope)
        raise SafetyError(
            f"Invalid dependency scope '{value}'. Valid values: all, {valid}."
        ) from exc


def iter_specifications(report) -> Iterable[Tuple[object, object, object]]:
    """Yield ``(file_model, dependency, specification)`` triples from a report."""
    for project in getattr(report, "projects", []) or []:
        for file_model in getattr(project, "files", []) or []:
            for dependency in file_model.results.dependencies:
                for specification in dependency.specifications:
                    yield file_model, dependency, specification


def count_findings(
    report,
    predicate: Optional[Callable[[object], bool]] = None,
) -> Tuple[int, int]:
    """Return ``(shown, hidden)`` non-ignored vulnerability counts."""
    shown = 0
    hidden = 0
    for _, _, specification in iter_specifications(report):
        for vulnerability in specification.vulnerabilities:
            if vulnerability.ignored:
                continue
            if predicate is None or predicate(vulnerability):
                shown += 1
            else:
                hidden += 1
    return shown, hidden


def prune_report(report, selected_scope: Optional[DependencyScope]) -> Dict[str, int]:
    """
    Prune in-place the vulnerabilities attached to a report according to the
    selected dependency layer.

    Pruned vulnerabilities are not deleted from the underlying models: they
    are moved to a per-file ``hidden_vulnerabilities`` list so the pruned
    report still carries every finding, categorized by layer.

    Returns a summary mapping with the number of shown/hidden vulnerabilities.
    """
    summary = {"shown": 0, "hidden": 0}
    if selected_scope is None:
        shown, hidden = count_findings(report)
        summary["shown"] = shown
        return summary

    hidden_by_file: Dict[int, List[object]] = {}

    for project in getattr(report, "projects", []) or []:
        for file_index, file_model in enumerate(getattr(project, "files", []) or []):
            for dependency in file_model.results.dependencies:
                for specification in dependency.specifications:
                    kept: List[object] = []
                    for vulnerability in specification.vulnerabilities:
                        vulnerability_scope = getattr(
                            vulnerability, "dependency_scope", None
                        )
                        if (
                            vulnerability.ignored
                            or vulnerability_scope == selected_scope.value
                        ):
                            kept.append(vulnerability)
                            if not vulnerability.ignored:
                                summary["shown"] += 1
                        else:
                            setattr(
                                vulnerability,
                                "_scope_spec_id",
                                id(specification),
                            )
                            hidden_by_file.setdefault(file_index, []).append(
                                vulnerability
                            )
                            if not vulnerability.ignored:
                                summary["hidden"] += 1
                    specification.vulnerabilities = kept

    for project in getattr(report, "projects", []) or []:
        for file_index, vulnerabilities in hidden_by_file.items():
            file_model = project.files[file_index]
            existing = getattr(file_model, "hidden_vulnerabilities", None) or []
            file_model.hidden_vulnerabilities = existing + vulnerabilities

    return summary


def restore_report(report) -> None:
    """
    Undo an in-place :func:`prune_report` by moving every hidden
    vulnerability back onto its original specification.

    This lets the local, pruned output be produced while the unmodified full
    report is still uploaded to the Safety platform, guaranteeing that no
    finding is lost upstream.
    """
    for project in getattr(report, "projects", []) or []:
        for file_model in getattr(project, "files", []) or []:
            hidden = getattr(file_model, "hidden_vulnerabilities", None)
            if not hidden:
                if hasattr(file_model, "hidden_vulnerabilities"):
                    file_model.hidden_vulnerabilities = []
                continue

            by_spec: Dict[int, List[object]] = {}
            remaining: List[object] = []
            for vulnerability in hidden:
                spec_id = getattr(vulnerability, "_scope_spec_id", None)
                if spec_id is not None:
                    by_spec.setdefault(spec_id, []).append(vulnerability)
                else:
                    remaining.append(vulnerability)

            for dependency in file_model.results.dependencies:
                for specification in dependency.specifications:
                    restored = by_spec.pop(id(specification), [])
                    if restored:
                        specification.vulnerabilities = (
                            list(specification.vulnerabilities) + restored
                        )

            # Anything that cannot be mapped back is retained on the file so
            # the data is never silently dropped.
            for unmatched in by_spec.values():
                remaining.extend(unmatched)
            file_model.hidden_vulnerabilities = remaining


def build_scope_basis(report) -> Dict[str, Any]:
    """
    Build the serializable classification basis for a full scan report.

    The output explains, for every inspected file and package, why it was
    classified as direct or transitive. It is both rendered on screen and
    embedded in JSON exports so the pruning decision is auditable.
    """
    basis: Dict[str, Any] = {"files": []}

    for project in getattr(report, "projects", []) or []:
        for file_model in getattr(project, "files", []) or []:
            packages: Dict[str, Dict[str, Any]] = {}
            direct_count = 0
            transitive_count = 0

            for dependency in file_model.results.dependencies:
                scope = getattr(dependency, "dependency_scope", None)
                if scope is None:
                    scope = DependencyScope.TRANSITIVE.value
                if scope == DependencyScope.DIRECT.value:
                    direct_count += 1
                else:
                    transitive_count += 1

                packages[dependency.name] = {
                    "scope": scope,
                    "reason": getattr(dependency, "dependency_scope_reason", ""),
                    "sources": list(
                        getattr(dependency, "dependency_scope_sources", []) or []
                    ),
                }

            basis["files"].append(
                {
                    "location": str(file_model.location),
                    "type": file_model.file_type.value,
                    "direct_dependencies": direct_count,
                    "transitive_dependencies": transitive_count,
                    "packages": packages,
                }
            )

    return basis
