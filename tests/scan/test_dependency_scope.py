"""
Tests for dependency-layer classification and report pruning.

The end-to-end cases use three fixture projects whose direct/transitive
layout is known, mirroring the manual acceptance check:

1. requirements project: a direct requirements file plus a referenced file
   (``-r``) contributing transitive dependencies.
2. lock-file project: a poetry.lock with explicit dependency edges.
3. virtual-environment project: installed distributions with METADATA
   Requires-Dist edges.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from dparse import filetypes, parse

from safety.constants import DB_CACHE_FILE
from safety.scan.dependency_scope import (
    DependencyScope,
    build_scope_basis,
    classify_dependency_file,
    lock_root_packages,
    parse_scope,
    prune_report,
    restore_report,
)

TEST_DB_DIR = Path(__file__).resolve().parent.parent / "test_db"


def _load_test_db() -> dict:
    insecure = json.loads((TEST_DB_DIR / "insecure.json").read_text())
    insecure_full = json.loads((TEST_DB_DIR / "insecure_full.json").read_text())

    # The shipped fixture DB only contains django; add a second vulnerable
    # package so direct and transitive layers can each carry a finding.
    insecure["vulnerable_packages"]["insecure-package"] = ["<1.0"]
    insecure_full["vulnerable_packages"]["insecure-package"] = [
        {
            "specs": ["<1.0"],
            "advisory": "Test advisory for insecure-package",
            "transitive": False,
            "more_info_path": "/v/test/insecure-package",
            "ids": [{"type": "pyup", "id": "insecure-package-id"}],
            "affected_versions": ["0.1"],
            "fixed_versions": ["1.0"],
        }
    ]
    insecure_full["meta"]["packages"]["insecure-package"] = {
        "secure_versions": ["1.0"],
        "insecure_versions": ["0.1"],
        "latest_version": "1.0",
        "latest_secure_version": "1.0",
        "more_info_path": "/p/pypi/insecure-package/",
    }
    return {"insecure.json": insecure, "insecure_full.json": insecure_full}


class CachedDBTestCase(unittest.TestCase):
    def setUp(self) -> None:
        os.makedirs(os.path.dirname(DB_CACHE_FILE), exist_ok=True)
        self._previous_cache = None
        if DB_CACHE_FILE.exists():
            self._previous_cache = DB_CACHE_FILE.read_text()

        databases = _load_test_db()
        cache_payload = {
            name: {"cached_at": 0, "db": db} for name, db in databases.items()
        }
        DB_CACHE_FILE.write_text(json.dumps(cache_payload))

    def tearDown(self) -> None:
        if self._previous_cache is None:
            DB_CACHE_FILE.unlink(missing_ok=True)
        else:
            DB_CACHE_FILE.write_text(self._previous_cache)


class ScopeParsingTests(unittest.TestCase):
    def test_parse_scope_values(self):
        self.assertIsNone(parse_scope(None))
        self.assertIsNone(parse_scope("all"))
        self.assertEqual(parse_scope("direct"), DependencyScope.DIRECT)
        self.assertEqual(parse_scope("TRANSITIVE"), DependencyScope.TRANSITIVE)

    def test_parse_scope_rejects_unknown(self):
        from safety.errors import SafetyError

        with self.assertRaises(SafetyError):
            parse_scope("sideways")


class RequirementsClassificationTests(unittest.TestCase):
    def test_direct_and_referenced_file_are_separated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sub").mkdir()
            (root / "requirements.txt").write_text(
                "django==1.8\n-r sub/transitive.txt\n"
            )
            (root / "sub" / "transitive.txt").write_text("insecure-package==0.1\n")

            content = (root / "requirements.txt").read_text()
            dependency_file = parse(
                content,
                path=str(root / "requirements.txt"),
                resolve=True,
            )
            report = classify_dependency_file(
                dependency_file,
                dependency_file.resolved_dependencies,
                is_lock_file=False,
            )

            self.assertEqual(report.scope_of("django"), DependencyScope.DIRECT)
            self.assertEqual(
                report.scope_of("insecure-package"),
                DependencyScope.TRANSITIVE,
            )
            self.assertEqual(report.direct_count, 1)
            self.assertEqual(report.transitive_count, 1)

    def test_pyproject_declarations_are_direct(self):
        with tempfile.TemporaryDirectory() as tmp:
            pyproject = Path(tmp) / "pyproject.toml"
            pyproject.write_text(
                '[project]\nname = "demo"\n' 'dependencies = ["django==1.8"]\n'
            )
            dependency_file = parse(
                pyproject.read_text(),
                path=str(pyproject),
                resolve=True,
            )
            report = classify_dependency_file(
                dependency_file,
                dependency_file.resolved_dependencies,
                is_lock_file=False,
                is_pyproject=True,
            )
            self.assertEqual(report.scope_of("django"), DependencyScope.DIRECT)


class LockClassificationTests(unittest.TestCase):
    def test_poetry_lock_roots_and_transitives(self):
        content = (
            '[[package]]\nname = "django"\nversion = "1.8"\n\n'
            '[[package]]\nname = "insecure-package"\nversion = "0.1"\n\n'
            '[package.dependencies]\nrequests = "*"\n\n'
            '[[package]]\nname = "requests"\nversion = "2.0"\n'
        )
        roots, parents = lock_root_packages(
            filetypes.poetry_lock, content, "poetry.lock"
        )
        self.assertEqual(roots, {"django", "insecure-package"})
        self.assertEqual(parents, {"requests": ["insecure-package"]})

        dependency_file = parse(
            content, path="poetry.lock", file_type=filetypes.poetry_lock
        )
        report = classify_dependency_file(
            dependency_file,
            dependency_file.resolved_dependencies,
            is_lock_file=True,
            lock_root_names=roots,
            lock_parents=parents,
        )
        self.assertEqual(report.scope_of("requests"), DependencyScope.TRANSITIVE)
        self.assertEqual(report.scope_of("django"), DependencyScope.DIRECT)

    def test_pipfile_lock_uses_native_edges(self):
        content = json.dumps(
            {
                "default": {
                    "django": {"version": "==1.8", "hashes": []},
                    "insecure-package": {
                        "version": "==0.1",
                        "hashes": [],
                        "dependencies": {"requests": "*"},
                    },
                    "requests": {"version": "==2.0", "hashes": []},
                },
                "develop": {},
            }
        )
        roots, parents = lock_root_packages(
            filetypes.pipfile_lock, content, "Pipfile.lock"
        )
        self.assertEqual(roots, {"django", "insecure-package"})
        dependency_file = parse(
            content,
            path="Pipfile.lock",
            file_type=filetypes.pipfile_lock,
        )
        report = classify_dependency_file(
            dependency_file,
            dependency_file.resolved_dependencies,
            is_lock_file=True,
            lock_root_names=roots,
            lock_parents=parents,
        )
        self.assertEqual(report.scope_of("requests"), DependencyScope.TRANSITIVE)


class VirtualEnvironmentClassificationTests(CachedDBTestCase):
    def _build_env(self, root: Path) -> Path:
        site_packages = root / "lib" / "python3.14" / "site-packages"
        site_packages.mkdir(parents=True)
        (root / "pyvenv.cfg").write_text("home = /usr\n")

        distributions = {
            "Django-1.8": ("Django", "1.8", []),
            "insecure_package-0.1": (
                "insecure-package",
                "0.1",
                ["Requires-Dist: requests (>=2.0)"],
            ),
            "requests-2.0": (
                "requests",
                "2.0",
                ["Requires-Dist: urllib3"],
            ),
            "urllib3-1.0": ("urllib3", "1.0", []),
        }
        for folder, (name, version, extra) in distributions.items():
            metadata = site_packages / folder / "METADATA"
            metadata.parent.mkdir(parents=True)
            lines = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
            lines += extra
            metadata.write_text("\n".join(lines) + "\n")
        return site_packages

    def test_environment_leaves_are_direct(self):
        from safety.scan.dependency_scope import (
            build_env_reverse_dependencies,
        )
        from safety.scan.ecosystems.python.dependencies import (
            read_virtual_environment_dependencies,
        )

        class _Inspectable:
            class file:
                name = ""

            file_type = None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site_packages = self._build_env(root)
            _Inspectable.file.name = str(root / "pyvenv.cfg")

            reverse = build_env_reverse_dependencies(site_packages)
            self.assertEqual(
                reverse,
                {
                    "requests": {"insecure-package"},
                    "urllib3": {"requests"},
                },
            )

            dependencies = list(read_virtual_environment_dependencies(_Inspectable()))
            scopes = {
                dep.name.lower().replace("_", "-"): dep.dependency_scope
                for dep in dependencies
            }
            self.assertEqual(scopes["django"], DependencyScope.DIRECT.value)
            self.assertEqual(scopes["insecure-package"], DependencyScope.DIRECT.value)
            self.assertEqual(scopes["requests"], DependencyScope.TRANSITIVE.value)
            self.assertEqual(scopes["urllib3"], DependencyScope.TRANSITIVE.value)


class ReportPruningTests(CachedDBTestCase):
    class _StubProject:
        def __init__(self, files):
            self.files = files

    class _StubReport:
        def __init__(self, project):
            self.projects = [project]

    @staticmethod
    def _vulnerability(package_name: str, scope: str):
        from safety_schemas.models import Vulnerability

        vulnerability = Vulnerability(
            vulnerability_id=f"{package_name}-id",
            package_name=package_name,
            ignored=False,
            vulnerable_spec={"<1.0"},
        )
        vulnerability.dependency_scope = scope
        vulnerability.dependency_scope_reason = "test reason"
        vulnerability.dependency_scope_sources = [f"{package_name}==1"]
        return vulnerability

    def _build_report(self):
        from safety_schemas.models import (
            FileType,
            PythonDependency,
            PythonSpecification,
        )

        def make_spec(raw: str, scope: str):
            specification = PythonSpecification(raw)
            specification.dependency_scope = scope
            specification.dependency_scope_reason = "test reason"
            specification.dependency_scope_sources = [raw]
            specification.vulnerabilities = [
                self._vulnerability(
                    specification.name,
                    scope,
                )
            ]
            return specification

        direct_spec = make_spec("django==1.8", DependencyScope.DIRECT.value)
        transitive_spec = make_spec(
            "insecure-package==0.1", DependencyScope.TRANSITIVE.value
        )

        direct_dep = PythonDependency(
            name="django", version="1.8", specifications=[direct_spec]
        )
        direct_dep.dependency_scope = DependencyScope.DIRECT.value
        direct_dep.dependency_scope_reason = "test reason"
        direct_dep.dependency_scope_sources = ["django==1.8"]

        transitive_dep = PythonDependency(
            name="insecure-package",
            version="0.1",
            specifications=[transitive_spec],
        )
        transitive_dep.dependency_scope = DependencyScope.TRANSITIVE.value
        transitive_dep.dependency_scope_reason = "test reason"
        transitive_dep.dependency_scope_sources = ["insecure-package==0.1"]

        class _Results:
            dependencies = [direct_dep, transitive_dep]

        class _File:
            location = Path("/project/requirements.txt")
            file_type = FileType.REQUIREMENTS_TXT
            results = _Results()

        return self._StubReport(self._StubProject([_File()]))

    def test_pruning_keeps_every_finding_categorized(self):
        report = self._build_report()

        basis = build_scope_basis(report)
        package_basis = basis["files"][0]["packages"]
        self.assertEqual(
            package_basis["django"]["scope"],
            DependencyScope.DIRECT.value,
        )
        self.assertEqual(
            package_basis["insecure-package"]["scope"],
            DependencyScope.TRANSITIVE.value,
        )

        direct_summary = prune_report(report, DependencyScope.DIRECT)

        remaining = [
            vulnerability.package_name
            for _, _, specification in _iter_all_specs(report)
            for vulnerability in specification.vulnerabilities
        ]
        self.assertEqual(remaining, ["django"])

        hidden = [
            vulnerability.package_name
            for file_model in report.projects[0].files
            for vulnerability in getattr(file_model, "hidden_vulnerabilities", [])
        ]
        self.assertEqual(hidden, ["insecure-package"])
        self.assertEqual(direct_summary, {"shown": 1, "hidden": 1})

    def test_transitive_pruning_hides_direct_only(self):
        report = self._build_report()
        summary = prune_report(report, DependencyScope.TRANSITIVE)
        self.assertEqual(summary, {"shown": 1, "hidden": 1})
        remaining = [
            vulnerability.package_name
            for _, _, specification in _iter_all_specs(report)
            for vulnerability in specification.vulnerabilities
        ]
        self.assertEqual(remaining, ["insecure-package"])

    def test_all_scope_prunes_nothing(self):
        report = self._build_report()
        summary = prune_report(report, None)
        self.assertEqual(summary, {"shown": 2, "hidden": 0})

    def test_restore_brings_back_every_hidden_finding(self):
        report = self._build_report()
        before = {
            (
                specification.name,
                vulnerability.vulnerability_id,
            )
            for _, _, specification in _iter_all_specs(report)
            for vulnerability in specification.vulnerabilities
        }

        prune_report(report, DependencyScope.DIRECT)
        restore_report(report)

        after = {
            (
                specification.name,
                vulnerability.vulnerability_id,
            )
            for _, _, specification in _iter_all_specs(report)
            for vulnerability in specification.vulnerabilities
        }
        self.assertEqual(before, after)
        for _, file_model, _ in _iter_files(report):
            self.assertEqual(getattr(file_model, "hidden_vulnerabilities", []), [])


def _iter_all_specs(report):
    from safety.scan.dependency_scope import iter_specifications

    return list(iter_specifications(report))


def _iter_files(report):
    for project in report.projects:
        for file_model in project.files:
            yield project, file_model, None


if __name__ == "__main__":
    unittest.main()
