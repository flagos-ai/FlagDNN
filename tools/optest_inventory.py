# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Build the optest inventory from the selected backend's test manifests."""

import sys

import run_tests
import yaml  # type: ignore[import-untyped]


def inventory(platform: str) -> dict:
    adapter = run_tests.load_platform_adapter(platform)
    if adapter is None:
        raise ValueError(f"Missing test adapter for {platform}")
    manifests = adapter.select_operator_manifests(
        run_tests.operator_manifests()
    )
    appointed = run_tests.requested_operators(
        manifests, ["functional", "benchmark"], None, None, appoint=True
    )["functional"]
    # Other paired operators remain available for explicit selections.
    paired = set(manifests["functional"]) & set(manifests["benchmark"])
    return {
        "ops": [
            {
                "id": op,
                "labels": ["FlagDNN", platform],
                "stages": [{"stable": "appoint"}] if op in appointed else [],
            }
            for op in [*appointed, *sorted(paired.difference(appointed))]
        ]
    }


if __name__ == "__main__":
    platform = sys.argv[1]
    catalog = inventory(platform)
    target = run_tests.ROOT / "build" / platform / "conf/operators.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(catalog, sort_keys=False), encoding="utf-8"
    )
