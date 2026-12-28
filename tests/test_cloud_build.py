"""Tests for running Cloud Build through the Python API clients."""

from __future__ import annotations

import json
import re
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import googleapiclient.discovery_cache
import pytest
from googleapiclient.http import HttpMockSequence

from sightkit_learn import cloud_build
from sightkit_learn.google_cloud import create_service


def _service(api: str, version: str, responses: list[tuple[dict, Any]]) -> Any:
    """Build a discovery client whose HTTP calls return ``responses`` in order."""
    document = (
        Path(googleapiclient.discovery_cache.__file__).parent
        / "documents"
        / f"{api}.{version}.json"
    ).read_text()
    sequence = [({"status": "200"}, document)]
    sequence += [
        (headers, body if isinstance(body, str) else json.dumps(body))
        for headers, body in responses
    ]
    return create_service(api, version, http=HttpMockSequence(sequence))


def _git_repository(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, timeout=60)
    (root / ".gitignore").write_text("ignored/\n")
    (root / "tracked.txt").write_text("tracked")
    (root / "gone.txt").write_text("gone")
    subprocess.run(["git", "add", "."], cwd=root, check=True, timeout=60)
    (root / "gone.txt").unlink()
    (root / "new.txt").write_text("untracked")
    (root / "ignored").mkdir()
    (root / "ignored" / "big.bin").write_text("x")
    return root


def test_source_files_are_tracked_plus_unignored_untracked(tmp_path: Path) -> None:
    root = _git_repository(tmp_path)

    assert cloud_build.source_files(root) == [".gitignore", "new.txt", "tracked.txt"]


def test_source_files_leave_out_what_gcloudignore_excludes(tmp_path: Path) -> None:
    root = _git_repository(tmp_path)
    (root / ".gcloudignore").write_text(
        "#!include:.gitignore\n.vscode/\ndocs/\n!docs/keep.md\n"
    )
    (root / ".vscode").mkdir()
    (root / ".vscode" / "settings.json").write_text("{}")
    (root / "docs").mkdir()
    (root / "docs" / "keep.md").write_text("keep")
    (root / "docs" / "tracked.md").write_text("tracked")
    subprocess.run(["git", "add", "docs/tracked.md"], cwd=root, check=True, timeout=60)

    assert cloud_build.source_files(root) == [
        ".gcloudignore",
        ".gitignore",
        "new.txt",
        "tracked.txt",
    ]


def test_source_archive_holds_relative_paths(tmp_path: Path) -> None:
    root = _git_repository(tmp_path)
    files = cloud_build.source_files(root)

    archive = cloud_build.write_source_archive(root, files, tmp_path / "s.tar.gz")

    with tarfile.open(archive) as tar:
        assert sorted(tar.getnames()) == files
        member = tar.extractfile("tracked.txt")
        assert member is not None
        assert member.read() == b"tracked"


def test_source_object_name_is_unique_per_call() -> None:
    names = [
        cloud_build.source_object_name(clock=lambda: 1700000000.5) for _ in range(2)
    ]

    assert names[0] != names[1]
    for name in names:
        assert re.fullmatch(r"source/1700000000-[0-9a-f]+\.tar\.gz", name)


def test_build_request_adds_source_values_and_identity() -> None:
    config = {"steps": [{"name": "docker"}], "substitutions": {"_A": "1", "_B": "2"}}

    body = cloud_build.build_request(
        config,
        bucket="p_cloudbuild",
        source_object="source/1-abc.tar.gz",
        substitutions={"_B": "override"},
        service_account="projects/p/serviceAccounts/sa@p.iam.gserviceaccount.com",
    )

    assert body["source"] == {
        "storageSource": {"bucket": "p_cloudbuild", "object": "source/1-abc.tar.gz"}
    }
    assert body["substitutions"] == {"_A": "1", "_B": "override"}
    assert body["serviceAccount"].endswith("sa@p.iam.gserviceaccount.com")
    assert config == {
        "steps": [{"name": "docker"}],
        "substitutions": {"_A": "1", "_B": "2"},
    }


def test_create_and_wait_follow_the_build_to_its_end() -> None:
    service = _service(
        "cloudbuild",
        "v1",
        [
            (
                {"status": "200"},
                {"metadata": {"build": {"id": "b1", "status": "QUEUED"}}},
            ),
            ({"status": "200"}, {"id": "b1", "status": "WORKING"}),
            ({"status": "200"}, {"id": "b1", "status": "WORKING"}),
            ({"status": "200"}, {"id": "b1", "status": "SUCCESS"}),
        ],
    )
    statuses: list[str] = []
    sleeps: list[float] = []

    queued = cloud_build.create_build(
        service, project="p", region="us-east4", body={"steps": []}
    )
    build = cloud_build.wait_for_build(
        service,
        cloud_build.build_name("p", "us-east4", queued["id"]),
        sleep=sleeps.append,
        on_status=statuses.append,
    )

    assert build["status"] == "SUCCESS"
    assert statuses == ["WORKING", "SUCCESS"]
    assert sleeps == [cloud_build.POLL_SECONDS, cloud_build.POLL_SECONDS]


def test_build_log_lines_read_every_page() -> None:
    service = _service(
        "logging",
        "v2",
        [
            (
                {"status": "200"},
                {
                    "entries": [{"textPayload": "Step #0"}, {"jsonPayload": {}}],
                    "nextPageToken": "t2",
                },
            ),
            ({"status": "200"}, {"entries": [{"textPayload": "DONE"}]}),
        ],
    )

    assert cloud_build.build_log_lines(service, "p", "b1") == ["Step #0", "DONE"]


@pytest.mark.parametrize(
    "status", ["CANCELLED", "EXPIRED", "FAILURE", "INTERNAL_ERROR", "TIMEOUT"]
)
def test_every_failure_status_ends_the_wait(status: str) -> None:
    service = _service("cloudbuild", "v1", [({"status": "200"}, {"status": status})])

    build = cloud_build.wait_for_build(
        service,
        "projects/p/locations/r/builds/b",
        sleep=lambda _: pytest.fail("the wait did not end"),
    )

    assert build["status"] == status


def _script_http(tmp_path: Path, final_status: str) -> HttpMockSequence:
    def document(api: str, version: str) -> str:
        return (
            Path(googleapiclient.discovery_cache.__file__).parent
            / "documents"
            / f"{api}.{version}.json"
        ).read_text()

    ok = {"status": "200"}
    return HttpMockSequence(
        [
            (ok, document("storage", "v1")),
            (ok, document("cloudbuild", "v1")),
            (ok, document("logging", "v2")),
            (ok, json.dumps({"name": "source/x.tar.gz"})),
            (ok, json.dumps({"metadata": {"build": {"id": "b1", "logUrl": "u"}}})),
            (ok, json.dumps({"id": "b1", "status": final_status})),
            (ok, json.dumps({"entries": [{"textPayload": "Step #0: ok"}]})),
        ]
    )


@pytest.mark.parametrize(("status", "code"), [("SUCCESS", 0), ("FAILURE", 1)])
def test_submit_script_packs_builds_and_prints_the_log(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    status: str,
    code: int,
) -> None:
    from scripts.cloud import submit_cloud_build as script

    root = _git_repository(tmp_path)
    config = tmp_path / "cloudbuild.yaml"
    config.write_text("steps:\n  - name: docker\n")

    result = script.submit(
        project="p",
        region="us-east4",
        config_path=config,
        service_account="sa@p.iam.gserviceaccount.com",
        substitutions={"_TRAINING_IMAGE": "image"},
        source_bucket="p_cloudbuild",
        root=root,
        http=_script_http(tmp_path, status),
    )

    output = capsys.readouterr()
    assert result == code
    assert "Step #0: ok" in output.err
    assert f"RESULT BUILD              {status} id=b1" in output.err
    assert output.out == ("b1\n" if code == 0 else "")


def test_submit_script_needs_a_config_with_steps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts.cloud import submit_cloud_build as script

    config = tmp_path / "empty.yaml"
    config.write_text("images: []\n")

    result = script.submit(
        project="p",
        region="r",
        config_path=config,
        service_account="sa",
        substitutions={},
        source_bucket="b",
    )

    assert result == 2
    assert "FAIL   CONFIG" in capsys.readouterr().err
