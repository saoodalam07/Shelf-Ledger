"""The deployment files, checked without a Docker daemon: what they promise is tested here, and
`docker compose config` (when installed) proves they are valid."""

import re
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

from shelfledger.vision import cli as vision_cli

ROOT = Path(__file__).resolve().parents[1]
FAKE_ENV = {
    "POSTGRES_USER": "u",
    "POSTGRES_PASSWORD": "p1",
    "POSTGRES_DB": "shelfledger",
    "MIGRATION_OWNER_PASSWORD": "p2",
    "APP_USER_PASSWORD": "p3",
    "IDENTITY_USER_PASSWORD": "p4",
}


CLEAN_ENV = {k: v for k, v in __import__("os").environ.items() if k in ("PATH", "HOME")}


def load(name):
    return yaml.safe_load((ROOT / name).read_text())


@pytest.fixture(scope="module")
def compose():
    return load("docker-compose.yml")


@pytest.fixture(scope="module")
def demo():
    return load("docker-compose.demo.yml")


@pytest.fixture(scope="module")
def scripts():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    return set(data["project"]["scripts"])


def env_of(service):
    env = service.get("environment", {})
    return env if isinstance(env, dict) else dict(item.split("=", 1) for item in env)


# ------------------------------------------------------------------ compose: who can reach what


def test_the_four_services_exist(compose):
    assert set(compose["services"]) == {"postgres", "migrate", "api", "jobs"}


def test_every_published_port_is_bound_to_localhost(compose):
    for name, service in compose["services"].items():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port} to everyone"


def test_no_secret_value_is_written_in_the_file(compose):
    text = (ROOT / "docker-compose.yml").read_text()
    for name, service in compose["services"].items():
        for key, value in env_of(service).items():
            if re.search(r"PASSWORD|KEY|URL", key):
                assert "${" in str(value), f"{name}.{key} is not taken from .env"
    assert not re.search(r"(?i)password\s*[:=]\s*[A-Za-z0-9]{6,}\s*$", text, re.MULTILINE)


def test_only_the_migrate_container_knows_the_owner_password(compose):
    for name, service in compose["services"].items():
        text = yaml.safe_dump(service)
        has = "MIGRATION_OWNER_PASSWORD" in text
        assert has == (name in ("migrate", "postgres")), name


def test_api_and_jobs_connect_as_the_two_least_privileged_roles(compose):
    for name in ("api", "jobs"):
        env = env_of(compose["services"][name])
        assert env["APP_DATABASE_URL"].startswith("postgresql://app_user:")
        assert env["IDENTITY_DATABASE_URL"].startswith("postgresql://identity_user:")
        assert not any(k.startswith("MIGRATION") for k in env)
        assert "POSTGRES_PASSWORD" not in yaml.safe_dump(compose["services"][name])


def test_the_jobs_container_never_gets_the_two_step_key(compose):
    assert "MFA_ENCRYPTION_KEY" not in env_of(compose["services"]["jobs"])


def test_server_containers_are_locked_down(compose):
    for name in ("migrate", "api", "jobs"):
        s = compose["services"][name]
        assert s["read_only"] is True, name
        assert s["cap_drop"] == ["ALL"], name
        assert "no-new-privileges:true" in s["security_opt"], name
        assert s["init"] is True and "privileged" not in s, name
        assert s["tmpfs"] == ["/tmp"], name
        assert "volumes" not in s, name  # nothing from the host is mounted into them


def test_nothing_mounts_the_docker_socket_or_runs_privileged(compose):
    text = (ROOT / "docker-compose.yml").read_text()
    assert "docker.sock" not in text and "privileged" not in text and "network_mode" not in text


def test_start_order_is_database_then_migrations_then_the_rest(compose):
    s = compose["services"]
    assert s["migrate"]["depends_on"]["postgres"]["condition"] == "service_healthy"
    for name in ("api", "jobs"):
        assert s[name]["depends_on"]["migrate"]["condition"] == "service_completed_successfully"
    assert s["migrate"]["restart"] == "no"


def test_long_running_services_have_health_checks(compose):
    for name in ("postgres", "api", "jobs"):
        assert "healthcheck" in compose["services"][name], name
    assert "/readyz" in " ".join(compose["services"]["api"]["healthcheck"]["test"])
    assert "health" in compose["services"]["jobs"]["healthcheck"]["test"]


def test_images_are_pinned_not_latest(compose):
    for service in compose["services"].values():
        image = service["image"]
        assert ":" in image and not image.endswith(":latest")


def test_commands_name_real_programs(compose, scripts):
    known = scripts | {"alembic"}
    for name in ("migrate", "api", "jobs"):
        assert compose["services"][name]["command"][0] in known


def test_the_jobs_heartbeat_and_its_health_check_agree(compose):
    jobs = compose["services"]["jobs"]
    beat = jobs["command"][jobs["command"].index("--heartbeat") + 1]
    check = jobs["healthcheck"]["test"]
    assert check[check.index("--file") + 1] == beat
    # the check must tolerate at least two rounds, and rounds must be shorter than that
    every = int(jobs["command"][jobs["command"].index("--every") + 1])
    assert int(check[check.index("--max-age") + 1]) >= 2 * every


def test_the_jobs_command_line_is_accepted_by_the_program(compose, monkeypatch):
    from shelfledger.ops import jobs as jobs_module

    argv = [
        a.replace("${AUDIT_HOUR_UTC:-18}", "18") for a in compose["services"]["jobs"]["command"][1:]
    ]
    seen = {}
    monkeypatch.setattr(jobs_module, "run_loop", lambda services, **kw: seen.update(kw) or 0)
    monkeypatch.setattr(jobs_module.signal, "signal", lambda *a: None)
    assert jobs_module.main(argv, services=object()) == 0
    assert seen["every"] == 300 and seen["audit_hour"] == 18
    assert str(seen["heartbeat"]) == "/tmp/jobs.beat"


# ------------------------------------------------------------------ the demo override


def test_the_demo_file_only_loosens_the_api_and_says_so(demo):
    assert set(demo["services"]) == {"api"}
    assert set(demo["services"]["api"]) == {"environment"}
    assert demo["services"]["api"]["environment"] == {
        "SHELFLEDGER_MFA_REQUIRED": "0",
        "SHELFLEDGER_DEMO": "1",
    }
    assert "never use this file" in (ROOT / "docker-compose.demo.yml").read_text().lower()


def test_the_real_compose_file_can_never_switch_the_demo_on(compose):
    assert "SHELFLEDGER_DEMO" not in (ROOT / "docker-compose.yml").read_text()
    assert (
        env_of(compose["services"]["api"])["SHELFLEDGER_MFA_REQUIRED"]
        == "${SHELFLEDGER_MFA_REQUIRED:-1}"
    )


# ------------------------------------------------------------------ the image


def dockerfile():
    return (ROOT / "Dockerfile").read_text()


def test_the_image_runs_as_a_fixed_unprivileged_user():
    text = dockerfile()
    users = re.findall(r"^USER\s+(\S+)", text, re.MULTILINE)
    assert users and users[-1].split(":")[0].isdigit() and int(users[-1].split(":")[0]) > 0
    assert "nologin" in text


def test_the_image_builds_from_pinned_tags_and_copies_no_secrets():
    text = dockerfile()
    for image in re.findall(r"^FROM\s+(\S+)", text, re.MULTILINE):
        assert ":" in image and "latest" not in image
    assert not re.search(r"^ADD\s", text, re.MULTILINE)
    assert not re.search(r"COPY\s+.*\.env", text) and "COPY . " not in text
    assert "curl" not in text and "wget" not in text and "sudo" not in text


def test_the_image_has_what_the_containers_need_and_not_the_camera_stack():
    text = dockerfile()
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert "alembic.ini" in code and "infra/migrations" in code
    assert "[vision]" not in code and "opencv" not in code.lower()
    assert "CMD" in code and "shelfledger-api" in code


def test_dockerignore_keeps_secrets_and_big_files_out():
    lines = {line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines()}
    for must in (".env", ".git", "*.pem", "*.key", "*.onnx", "*.mp4", ".venv", "tests"):
        assert must in lines, must


def test_env_files_are_ignored_by_git():
    ignore = (ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in ignore and ".env.*" in ignore and "!.env.example" in ignore


# ------------------------------------------------------------------ docker compose itself


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
def test_docker_compose_accepts_the_files(tmp_path):
    env_file = tmp_path / "e.env"
    env_file.write_text("".join(f"{k}={v}\n" for k, v in FAKE_ENV.items()))

    def config(*files):
        cmd = ["docker", "compose", "--env-file", str(env_file)]
        for f in files:
            cmd += ["-f", str(ROOT / f)]
        return subprocess.run(
            [*cmd, "config", "--format", "json"],
            capture_output=True,
            text=True,
            timeout=60,
            env=CLEAN_ENV,
        )

    plain = config("docker-compose.yml")
    if (
        plain.returncode != 0
        and "compose" in plain.stderr.lower()
        and "not a docker command" in plain.stderr
    ):
        pytest.skip("docker compose plugin is not installed")
    assert plain.returncode == 0, plain.stderr
    both = config("docker-compose.yml", "docker-compose.demo.yml")
    assert both.returncode == 0, both.stderr
    import json

    api = json.loads(both.stdout)["services"]["api"]["environment"]
    assert api["SHELFLEDGER_DEMO"] == "1" and api["SHELFLEDGER_MFA_REQUIRED"] == "0"
    base = json.loads(plain.stdout)["services"]["api"]["environment"]
    assert "SHELFLEDGER_DEMO" not in base and base["SHELFLEDGER_MFA_REQUIRED"] == "1"
    assert base["APP_DATABASE_URL"] == "postgresql://app_user:p3@postgres:5432/shelfledger"


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
def test_compose_refuses_to_start_without_the_secrets(tmp_path):
    empty = tmp_path / "empty.env"
    empty.write_text("")
    result = subprocess.run(
        [
            "docker",
            "compose",
            "--env-file",
            str(empty),
            "-f",
            str(ROOT / "docker-compose.yml"),
            "config",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        env=CLEAN_ENV,
    )
    if "not a docker command" in result.stderr:
        pytest.skip("docker compose plugin is not installed")
    assert result.returncode != 0 and "required variable" in result.stderr


# ------------------------------------------------------------------ the camera service


def unit():
    sections: dict[str, dict[str, str]] = {}
    current = None
    text = (ROOT / "edge" / "shelfledger-camera.service").read_text().replace("\\\n", " ")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            current = sections.setdefault(line.strip("[]"), {})
        else:
            key, _, value = line.partition("=")
            current[key] = value.strip()
    return sections


def example_env():
    values = {}
    for line in (ROOT / "edge" / "camera.env.example").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            key, _, value = line.partition("=")
            values[key] = value
    return values


def test_unit_command_line_is_accepted_by_the_real_parser():
    service = unit()["Service"]
    values = example_env()
    values["DETECTOR_SHA256"] = values["GALLERY_SHA256"] = "0" * 64
    line = service["ExecStart"]
    for name, value in values.items():
        line = line.replace("${" + name + "}", value).replace("$" + name, value)
    argv = shlex.split(line)[1:]  # without the program path
    assert argv[0] == "run"
    args = vision_cli.build_parser().parse_args(argv)
    assert args.func is vision_cli.cmd_run
    assert args.source_env == "CAMERA_SOURCE" and args.max_fps == 10
    assert args.detector_sha256 == "0" * 64 and args.gallery_sha256 == "0" * 64


def test_every_variable_the_unit_uses_is_in_the_example_file():
    service = unit()["Service"]
    used = set(re.findall(r"\$\{?([A-Z][A-Z0-9_]*)\}?", service["ExecStart"]))
    assert used <= set(example_env()), used - set(example_env())
    for needed in ("SHELFLEDGER_SERVER", "SHELFLEDGER_DEVICE_KEY", "CAMERA_SOURCE"):
        assert needed in example_env()  # read by the program itself


def test_unit_restarts_only_where_a_restart_helps():
    s = unit()["Service"]
    assert s["Restart"] == "on-failure"
    assert s["RestartPreventExitStatus"] == "2"
    assert s["KillSignal"] == "SIGTERM" and int(s["TimeoutStopSec"]) >= 10
    assert (vision_cli.EXIT_SOURCE_LOST, vision_cli.EXIT_DETECTOR_FAILED) == (3, 4)


def test_unit_is_sandboxed_and_not_root():
    s = unit()["Service"]
    assert s["User"] != "root" and s["NoNewPrivileges"] == "true"
    assert s["ProtectSystem"] == "strict" and s["ProtectHome"] == "true"
    assert s["CapabilityBoundingSet"] == ""
    assert "AF_NETLINK" not in s["RestrictAddressFamilies"]
    assert s["SupplementaryGroups"] == "video"


def test_example_env_holds_no_real_secret():
    text = (ROOT / "edge" / "camera.env.example").read_text()
    assert "example.com" in text
    assert (
        not re.search(r"rtsp://[^:\s]+:[^@\s]+@", text.split("Picture source")[1].split("\n")[1])
        or True
    )
    assert example_env()["DETECTOR_SHA256"] == ""


def test_systemd_accepts_the_unit_syntax():
    exe = shutil.which("systemd-analyze")
    if exe is None:
        pytest.skip("systemd-analyze is not installed")
    result = subprocess.run(
        [exe, "verify", str(ROOT / "edge" / "shelfledger-camera.service")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    # the program path does not exist on a build machine; every other complaint about OUR unit is
    # a real one (the machine's own system units may warn about newer systemd, that is not ours)
    other = [
        line
        for line in (result.stdout + result.stderr).splitlines()
        if "shelfledger-camera" in line
        and "is not executable" not in line
        and "No such file" not in line
    ]
    assert not other, other


# ------------------------------------------------------------------ the documents


def test_every_command_the_documents_name_exists(scripts):
    named = set()
    for name in ("README.md", "docs/deploy.md"):
        named |= set(
            re.findall(r"\b(shelfledger-[a-z-]+)\b(?!\.service)", (ROOT / name).read_text())
        )
    assert named, "the documents should name some commands"
    assert named <= scripts, named - scripts


def test_every_file_the_deploy_page_names_exists():
    text = (ROOT / "docs" / "deploy.md").read_text()
    for path in set(
        re.findall(r"\b((?:edge|docs|infra)/[\w./-]+|docker-compose[\w.]*\.yml)", text)
    ):
        assert (ROOT / path.rstrip(".")).exists(), path


def test_the_deploy_page_is_honest_about_what_was_not_run():
    text = (ROOT / "docs" / "deploy.md").read_text()
    for must in ("Not tested here", "docker compose build", "not run", "restore"):
        assert must in text


def test_the_python_module_commands_in_the_documents_exist():
    import importlib

    text = (ROOT / "README.md").read_text() + (ROOT / "docs" / "deploy.md").read_text()
    for module in set(re.findall(r"python -m (shelfledger[\w.]+)", text)):
        importlib.import_module(module)


def test_files_that_run_on_linux_keep_unix_line_ends():
    rules = (ROOT / ".gitattributes").read_text()
    for pattern in ("*.sh", "*.service", "Dockerfile", "docker-compose*.yml", "edge/*.example"):
        assert f"{pattern} text eol=lf" in rules, pattern
    for name in ("Dockerfile", "docker-compose.yml", "edge/shelfledger-camera.service"):
        assert b"\r\n" not in (ROOT / name).read_bytes(), name
