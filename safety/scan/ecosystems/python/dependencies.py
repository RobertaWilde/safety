from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys
from typing import Generator, List, Optional

from safety_schemas.models import FileType, PythonDependency
from safety_schemas.models.package import PythonSpecification
from ..base import InspectableFile
from dparse import parse, filetypes

from packaging.specifiers import SpecifierSet
from packaging.version import Version, parse as parse_version
from packaging.utils import canonicalize_name

from safety.scan.dependency_scope import (
    DependencyScope,
    ScopeReport,
    build_env_reverse_dependencies,
    classify_dependency_file,
    lock_root_packages,
)


def attach_scope(
    dependency: PythonDependency, scope_report: ScopeReport
) -> PythonDependency:
    """
    Attach the resolved dependency layer to a dependency and its specifications.

    ``safety-schemas`` models are external pydantic dataclasses, so the
    classification is stored as plain runtime attributes instead of new
    schema fields.
    """
    classification = scope_report.get(dependency.name)
    scope = classification.scope if classification else DependencyScope.TRANSITIVE
    reason = classification.reason if classification else ""
    sources = classification.sources if classification else []

    setattr(dependency, "dependency_scope", scope.value)
    setattr(dependency, "dependency_scope_reason", reason)
    setattr(dependency, "dependency_scope_sources", list(sources))
    setattr(dependency, "scope_report", scope_report)

    for specification in dependency.specifications:
        setattr(specification, "dependency_scope", scope.value)
        setattr(specification, "dependency_scope_reason", reason)
        setattr(specification, "dependency_scope_sources", list(sources))

    return dependency


def get_closest_ver(
    versions: List[str], version: Optional[str], spec: SpecifierSet
) -> dict:
    """
    Gets the closest version to the specified version within a list of versions.

    Args:
        versions (List[str]): The list of versions.
        version (Optional[str]): The target version.
        spec (SpecifierSet): The version specifier set.

    Returns:
        dict: A dictionary containing the upper and lower closest versions.
    """
    results: dict[str, str | Version | None] = {"upper": None, "lower": None}

    if (not version and not spec) or not versions:
        return results

    sorted_versions = sorted(versions, key=lambda ver: parse_version(ver), reverse=True)

    if not version:
        sorted_versions = spec.filter(sorted_versions, prereleases=False)

        upper = None
        lower = None

        try:
            sorted_versions = list(sorted_versions)
            upper = sorted_versions[0]
            lower = sorted_versions[-1]
            results["upper"] = upper
            results["lower"] = lower if upper != lower else None
        except IndexError:
            pass

        return results

    current_v = parse_version(version)

    for v in sorted_versions:
        index = parse_version(v)

        if index > current_v:
            results["upper"] = index

        if index < current_v:
            results["lower"] = index
            break

    return results


def is_pinned_requirement(spec: SpecifierSet) -> bool:
    """
    Checks if a requirement is pinned.

    Args:
        spec (SpecifierSet): The version specifier set.

    Returns:
        bool: True if the requirement is pinned, False otherwise.
    """
    if not spec or len(spec) != 1:
        return False

    specifier = next(iter(spec))

    return (
        specifier.operator == "==" and "*" != specifier.version[-1]
    ) or specifier.operator == "==="


def find_version(requirements: List[PythonSpecification]) -> Optional[str]:
    """
    Finds the version of a requirement.

    Args:
        requirements (List[PythonSpecification]): The list of requirements.

    Returns:
        Optional[str]: The version if found, otherwise None.
    """
    ver = None

    if len(requirements) != 1:
        return ver

    specs = requirements[0].specifier

    if is_pinned_requirement(specs):
        ver = next(iter(requirements[0].specifier)).version

    return ver


def is_supported_by_parser(path: str) -> bool:
    """
    Checks if the file path is supported by the parser.

    Args:
        path (str): The file path.

    Returns:
        bool: True if supported, False otherwise.
    """
    supported_types = (
        ".txt",
        ".in",
        ".yml",
        ".ini",
        "Pipfile",
        "Pipfile.lock",
        "setup.cfg",
        "poetry.lock",
    )
    return path.endswith(supported_types)


def parse_requirement(dep: str, found: Optional[str]) -> PythonSpecification:
    """
    Parses a requirement and creates a PythonSpecification object.

    Args:
        dep (str): The dependency string.
        found (Optional[str]): The found path.

    Returns:
        PythonSpecification: The parsed requirement.
    """
    req = PythonSpecification(dep)
    req.found = Path(found).resolve() if found else None

    if req.specifier == SpecifierSet(""):
        req.specifier = SpecifierSet(">=0")

    return req


def read_requirements(
    fh, resolve: bool = True
) -> Generator[PythonDependency, None, None]:
    """
    Reads requirements from a file-like object and (optionally) from referenced files.

    Args:
        fh: The file-like object to read from.
        resolve (bool): Whether to resolve referenced files.

    Returns:
        Generator[PythonDependency, None, None]: A generator of PythonDependency objects.
    """
    is_temp_file = not hasattr(fh, "name")
    path = None
    found = Path("temp_file")
    file_type = filetypes.requirements_txt
    absolute_path: Optional[Path] = None

    if not is_temp_file and is_supported_by_parser(fh.name):
        path = fh.name
        absolute_path = Path(path).resolve()
        found = absolute_path
        file_type = None

    content = fh.read()
    dependency_file = parse(content, path=path, resolve=resolve, file_type=file_type)

    scope_report = classify_dependency_file(
        dependency_file,
        dependency_file.resolved_dependencies,
        is_lock_file=False,
    )

    reqs_pkg = defaultdict(list)

    for req in dependency_file.resolved_dependencies:
        reqs_pkg[canonicalize_name(req.name)].append(req)

    for pkg, reqs in reqs_pkg.items():
        specifications = list(
            map(lambda req: parse_requirement(req, str(absolute_path)), reqs)
        )
        version = find_version(specifications)

        dependency = PythonDependency(
            name=pkg,
            version=version,
            specifications=specifications,
            found=found,
            absolute_path=absolute_path,
            insecure_versions=[],
            secure_versions=[],
            latest_version=None,
            latest_version_without_known_vulnerabilities=None,
            more_info_url=None,
        )
        attach_scope(dependency, scope_report)
        yield dependency


def read_dependencies(
    fh, resolve: bool = True
) -> Generator[PythonDependency, None, None]:
    """
    Reads dependencies from a file-like object.

    Args:
        fh: The file-like object to read from.
        resolve (bool): Whether to resolve referenced files.

    Returns:
        Generator[PythonDependency, None, None]: A generator of PythonDependency objects.
    """
    path = fh.name
    absolute_path = Path(path).resolve()
    found = absolute_path

    content = fh.read()
    dependency_file = parse(content, path=path, resolve=resolve)

    if str(path).endswith(filetypes.poetry_lock):
        file_type = filetypes.poetry_lock
    elif str(path).endswith(filetypes.pipfile_lock):
        file_type = filetypes.pipfile_lock
    elif str(path).endswith(filetypes.pyproject_toml):
        file_type = filetypes.pyproject_toml
    else:
        file_type = filetypes.requirements_txt

    is_lock_file = file_type in (filetypes.pipfile_lock, filetypes.poetry_lock)
    lock_root_names: set = set()
    lock_parents: dict = {}
    if is_lock_file:
        lock_root_names, lock_parents = lock_root_packages(file_type, content, path)
    scope_report = classify_dependency_file(
        dependency_file,
        dependency_file.resolved_dependencies,
        is_lock_file=is_lock_file,
        is_pyproject=file_type == filetypes.pyproject_toml,
        lock_root_names=lock_root_names,
        lock_parents=lock_parents,
    )

    reqs_pkg = defaultdict(list)

    for req in dependency_file.resolved_dependencies:
        reqs_pkg[canonicalize_name(req.name)].append(req)

    for pkg, reqs in reqs_pkg.items():
        specifications = list(
            map(lambda req: parse_requirement(req, str(absolute_path)), reqs)
        )
        version = find_version(specifications)

        dependency = PythonDependency(
            name=pkg,
            version=version,
            specifications=specifications,
            found=found,
            absolute_path=absolute_path,
            insecure_versions=[],
            secure_versions=[],
            latest_version=None,
            latest_version_without_known_vulnerabilities=None,
            more_info_url=None,
        )
        attach_scope(dependency, scope_report)
        yield dependency


def read_virtual_environment_dependencies(
    f: InspectableFile,
) -> Generator[PythonDependency, None, None]:
    """
    Reads dependencies from a virtual environment.

    Args:
        f (InspectableFile): The inspectable file representing the virtual environment.

    Returns:
        Generator[PythonDependency, None, None]: A generator of PythonDependency objects.
    """

    env_path = Path(f.file.name).resolve().parent

    if sys.platform.startswith("win"):
        site_pkgs_path = env_path / Path("Lib/site-packages/")
    else:
        site_pkgs_path = Path("lib/")
        try:
            site_pkgs_path = next((env_path / site_pkgs_path).glob("*/site-packages/"))
        except StopIteration:
            # Unable to find packages for foo env
            return

    if not site_pkgs_path.resolve().exists():
        # Unable to find packages for foo env
        return

    reverse_dependencies = build_env_reverse_dependencies(site_pkgs_path)

    dep_paths = site_pkgs_path.glob("*/METADATA")

    env_dependencies = []

    for path in dep_paths:
        if not path.is_file():
            continue

        dist_info_folder = path.parent
        dep_name, dep_version = dist_info_folder.name.replace(".dist-info", "").split(
            "-"
        )

        dependency = PythonDependency(
            name=dep_name,
            version=dep_version,
            specifications=[
                PythonSpecification(f"{dep_name}=={dep_version}", found=site_pkgs_path)
            ],
            found=site_pkgs_path,
            insecure_versions=[],
            secure_versions=[],
            latest_version=None,
            latest_version_without_known_vulnerabilities=None,
            more_info_url=None,
        )
        env_dependencies.append(dependency)

    if not env_dependencies:
        return []

    class _EnvDependencyMarker:
        """Minimal dparse-like object carrying the parsed package name."""

        def __init__(self, name: str) -> None:
            self.name = name
            self.line = name

    parsed_dependencies = [
        _EnvDependencyMarker(dependency.name) for dependency in env_dependencies
    ]

    class _EnvDependencyFile:
        dependencies = parsed_dependencies
        resolved_files = []

    scope_report = classify_dependency_file(
        _EnvDependencyFile(),
        parsed_dependencies,
        is_lock_file=False,
        reverse_dependencies=reverse_dependencies,
    )

    for dependency in env_dependencies:
        attach_scope(dependency, scope_report)

    return env_dependencies


def get_dependencies(f: InspectableFile) -> List[PythonDependency]:
    """
    Gets the dependencies for the given inspectable file.

    Args:
        f (InspectableFile): The inspectable file.

    Returns:
        List[PythonDependency]: A list of PythonDependency objects.
    """
    if not f.file_type:
        return []

    if f.file_type in [
        FileType.REQUIREMENTS_TXT,
        FileType.POETRY_LOCK,
        FileType.PIPENV_LOCK,
        FileType.PYPROJECT_TOML,
    ]:
        return list(read_dependencies(f.file, resolve=True))

    if f.file_type == FileType.VIRTUAL_ENVIRONMENT:
        return list(read_virtual_environment_dependencies(f))

    return []
