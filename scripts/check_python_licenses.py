#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:
    print("check_python_licenses.py requires Python 3.11+ for tomllib", file=sys.stderr)
    sys.exit(2)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "python-licenses.toml"
PYTHON_VERSION = "3.12"

CLASSIFIER_LICENSES = {
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: BSD License": "BSD",
    "License :: OSI Approved :: Historical Permission Notice and Disclaimer (HPND)": "HPND",
    "License :: OSI Approved :: ISC License (ISCL)": "ISC",
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
}

LICENSE_TEXT_NORMALIZATIONS = {
    "Apache 2.0 License": "Apache-2.0",
    "Apache License, Version 2.0": "Apache-2.0",
    "Apache-2.0": "Apache-2.0",
    "BSD": "BSD",
    "BSD-3-Clause": "BSD-3-Clause",
    "ISC License": "ISC",
    "MIT": "MIT",
    "MIT OR Apache-2.0": "MIT OR Apache-2.0",
    "MPL-2.0": "MPL-2.0",
    "MPL-2.0 AND MIT": "MPL-2.0 AND MIT",
}


@dataclass(frozen=True)
class Package:
    name: str
    version: str
    project: str


@dataclass(frozen=True)
class LicenseEvidence:
    value: str
    source: str


@dataclass(frozen=True)
class Finding:
    package: Package
    license_text: str
    reason: str


def normalize_name(name: str) -> str:
    normalized = []
    previous_was_separator = False
    for char in name.lower():
        if char in "-_.":
            if not previous_was_separator:
                normalized.append("-")
            previous_was_separator = True
        else:
            normalized.append(char)
            previous_was_separator = False
    return "".join(normalized)


def run_uv(args: list[str], cwd: Path) -> str:
    command = ["uv", *args]
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError:
        print("uv is required for Python dependency license checks", file=sys.stderr)
        sys.exit(2)
    except subprocess.CalledProcessError as exc:
        print(f"failed to run {' '.join(command)} in {cwd}", file=sys.stderr)
        if exc.stdout:
            print(exc.stdout, file=sys.stderr)
        if exc.stderr:
            print(exc.stderr, file=sys.stderr)
        sys.exit(exc.returncode)
    return result.stdout


def compile_pyproject(project: dict[str, Any]) -> str:
    pyproject_path = ROOT / project["path"]
    with pyproject_path.open("rb") as fh:
        pyproject = tomllib.load(fh)

    requirements: list[str] = []
    if project.get("include-build-system", False):
        requirements.extend(pyproject.get("build-system", {}).get("requires", []))

    project_table = pyproject.get("project", {})
    requirements.extend(project_table.get("dependencies", []))
    optional_dependencies = project_table.get("optional-dependencies", {})
    for extra in project.get("extras", []):
        requirements.extend(optional_dependencies.get(extra, []))

    if not requirements:
        return ""

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".in") as requirements_in:
        requirements_in.write("\n".join(requirements))
        requirements_in.write("\n")
        requirements_in.flush()
        return run_uv(
            [
                "pip",
                "compile",
                requirements_in.name,
                "--python-version",
                PYTHON_VERSION,
                "--universal",
                "--no-header",
                "--no-annotate",
                "--quiet",
            ],
            cwd=pyproject_path.parent,
        )


def export_uv_project(project: dict[str, Any]) -> str:
    cwd = ROOT / project["path"]
    args = [
        "export",
        "--python",
        PYTHON_VERSION,
        "--no-hashes",
        "--no-header",
        "--no-annotate",
        "--quiet",
    ]
    for group in project.get("groups", []):
        args.extend(["--group", group])
    if project.get("locked", False):
        args.append("--frozen")
    return run_uv(args, cwd=cwd)


def parse_requirements(output: str, project_name: str) -> set[Package]:
    packages: set[Package] = set()
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("-"):
            continue
        requirement = stripped.split(";", 1)[0].strip()
        if "==" not in requirement:
            continue
        name, version = requirement.split("==", 1)
        name = name.strip()
        version = version.strip()
        if not name or not version:
            continue
        packages.add(Package(normalize_name(name), version, project_name))
    return packages


def resolve_packages(config: dict[str, Any]) -> list[Package]:
    packages: set[Package] = set()
    for project in config.get("projects", []):
        resolver = project["resolver"]
        if resolver == "pyproject":
            output = compile_pyproject(project)
        elif resolver == "uv-export":
            output = export_uv_project(project)
        else:
            raise ValueError(f"unsupported resolver {resolver!r}")
        packages.update(parse_requirements(output, project["name"]))
    return sorted(packages, key=lambda package: (package.name, package.version, package.project))


def fetch_pypi_info(name: str, version: str) -> dict[str, Any]:
    quoted_name = urllib.parse.quote(name)
    quoted_version = urllib.parse.quote(version)
    url = f"https://pypi.org/pypi/{quoted_name}/{quoted_version}/json"
    try:
        with urllib.request.urlopen(url, timeout=15) as response:
            payload = json.load(response)
    except urllib.error.URLError as exc:
        print(f"failed to fetch metadata for {name}=={version}: {exc}", file=sys.stderr)
        sys.exit(2)
    return payload.get("info", {})


def pypi_metadata_version(version: str) -> str:
    # CPU/GPU wheels from non-PyPI indexes use PEP 440 local versions such as
    # 2.9.1+cpu. PyPI publishes metadata for the public base version.
    return version.split("+", 1)[0]


def strip_outer_parens(tokens: list[str]) -> list[str]:
    while len(tokens) >= 2 and tokens[0] == "(" and tokens[-1] == ")":
        depth = 0
        balanced = True
        for index, token in enumerate(tokens):
            if token == "(":
                depth += 1
            elif token == ")":
                depth -= 1
                if depth == 0 and index != len(tokens) - 1:
                    balanced = False
                    break
        if not balanced:
            break
        tokens = tokens[1:-1]
    return tokens


def split_top_level(tokens: list[str], operator: str) -> list[list[str]]:
    groups: list[list[str]] = [[]]
    depth = 0
    for token in tokens:
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        if depth == 0 and token == operator:
            groups.append([])
        else:
            groups[-1].append(token)
    return groups


def license_identifier_allowed(identifier: str, allowed: set[str]) -> bool:
    if identifier in allowed:
        return True
    if identifier == "BSD":
        return "BSD-2-Clause" in allowed and "BSD-3-Clause" in allowed
    return False


def expression_allowed(expression: str, allowed: set[str]) -> bool:
    tokens = expression_tokens(expression)
    return expression_tokens_allowed(strip_outer_parens(tokens), allowed)


def expression_tokens(expression: str) -> list[str]:
    tokens: list[str] = []
    current: list[str] = []
    for char in expression:
        if char in "()":
            if current:
                tokens.append("".join(current))
                current = []
            tokens.append(char)
        elif char.isspace():
            if current:
                tokens.append("".join(current))
                current = []
        else:
            current.append(char)
    if current:
        tokens.append("".join(current))
    return tokens


def expression_tokens_allowed(tokens: list[str], allowed: set[str]) -> bool:
    tokens = strip_outer_parens(tokens)
    if not tokens:
        return False

    or_groups = split_top_level(tokens, "OR")
    if len(or_groups) > 1:
        return any(expression_tokens_allowed(group, allowed) for group in or_groups)

    and_groups = split_top_level(tokens, "AND")
    if len(and_groups) > 1:
        return all(expression_tokens_allowed(group, allowed) for group in and_groups)

    if len(tokens) == 3 and tokens[1] == "WITH":
        return license_identifier_allowed(" ".join(tokens), allowed)

    if len(tokens) == 1:
        return license_identifier_allowed(tokens[0], allowed)

    return license_identifier_allowed(" ".join(tokens), allowed)


def normalize_license_text(value: str) -> str | None:
    normalized = " ".join(value.split())
    if not normalized or normalized.upper() == "UNKNOWN":
        return None
    return normalized


def collect_license_evidence(info: dict[str, Any]) -> list[LicenseEvidence]:
    evidence: list[LicenseEvidence] = []
    license_expression = info.get("license_expression")
    if license_expression:
        evidence.append(LicenseEvidence(license_expression, "license_expression"))

    license_text = info.get("license")
    if license_text:
        normalized = normalize_license_text(license_text)
        if normalized in LICENSE_TEXT_NORMALIZATIONS:
            evidence.append(LicenseEvidence(LICENSE_TEXT_NORMALIZATIONS[normalized], "license"))
        elif normalized:
            evidence.append(LicenseEvidence(normalized, "unmapped_license"))

    for classifier in info.get("classifiers", []):
        if classifier in CLASSIFIER_LICENSES:
            evidence.append(LicenseEvidence(CLASSIFIER_LICENSES[classifier], "classifier"))

    deduped: list[LicenseEvidence] = []
    seen: set[tuple[str, str]] = set()
    for item in evidence:
        key = (item.value, item.source)
        if key not in seen:
            deduped.append(item)
            seen.add(key)
    return deduped


def license_allowed(evidence: LicenseEvidence, allowed: set[str]) -> bool:
    if evidence.source == "unmapped_license":
        return False
    if evidence.source in {"classifier", "license", "license_expression"}:
        return expression_allowed(evidence.value, allowed)
    return False


def exception_allowed_licenses(package: Package, exceptions: list[dict[str, Any]]) -> set[str]:
    allowed: set[str] = set()
    for exception in exceptions:
        if normalize_name(exception["name"]) != package.name:
            continue
        if "version" in exception and str(exception["version"]) != package.version:
            continue
        allowed.update(exception.get("allow", []))
    return allowed


def check_packages_with_exceptions(
    packages: list[Package],
    allowed: set[str],
    exceptions: list[dict[str, Any]],
) -> list[Finding]:
    findings: list[Finding] = []
    info_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for package in packages:
        metadata_version = pypi_metadata_version(package.version)
        cache_key = (package.name, metadata_version)
        if cache_key not in info_cache:
            info_cache[cache_key] = fetch_pypi_info(package.name, metadata_version)

        evidence = collect_license_evidence(info_cache[cache_key])
        package_allowed = allowed | exception_allowed_licenses(package, exceptions)
        if any(license_allowed(item, package_allowed) for item in evidence):
            continue

        license_text = ", ".join(f"{item.value} ({item.source})" for item in evidence)
        if not license_text:
            license_text = "no recognized license metadata"
        findings.append(Finding(package, license_text, "license is not in python-licenses.toml allowlist"))
    return findings


def load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Python dependency licenses.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    config = load_config(args.config)
    licenses = config.get("licenses", {})
    allowed = set(licenses.get("allow", []))
    exceptions = licenses.get("exceptions", [])
    packages = resolve_packages(config)
    findings = check_packages_with_exceptions(packages, allowed, exceptions)

    projects = sorted({package.project for package in packages})
    print(f"checked {len(packages)} Python dependency entries across {len(projects)} projects")

    if not findings:
        print("all Python dependency licenses are allowed")
        return 0

    print("disallowed Python dependency licenses:", file=sys.stderr)
    for finding in findings:
        package = finding.package
        print(
            f"- {package.name}=={package.version} ({package.project}): "
            f"{finding.license_text}; {finding.reason}",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
