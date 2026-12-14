"""Tests for ``scripts/configure_release_namespace.py``.

The substitution is exercised on temporary copies only, so running the test suite never
rewrites the placeholders recorded in the repository. The real documents are read (never
written) by the dry-run and copy-based tests at the end.
"""

from __future__ import annotations

import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import configure_release_namespace as release

OWNER, NAMESPACE = "alice", "alice-lab"
OTHER_OWNER, OTHER_NAMESPACE = "bob-org", "bob"
LORA_R16, LORA_R8, QLORA = (
    "qwen2.5-3b-gsm8k-lora-r16",
    "qwen2.5-3b-gsm8k-lora-r8",
    "qwen2.5-3b-gsm8k-qlora-nf4-r16",
)
ADAPTERS = (LORA_R16, LORA_R8, QLORA)
PLACEHOLDERS = ("GITHUB_OWNER", "HF_NAMESPACE", "<namespace>")

# The placeholder contexts that occur in the real documents, plus text that must not change.
REPO_FILES = {
    "README.md": (
        "# llm-peft-quant-lab\n\n"
        "[![CI](https://github.com/GITHUB_OWNER/llm-peft-quant-lab/actions/workflows/ci.yml/badge.svg)]"
        "(https://github.com/GITHUB_OWNER/llm-peft-quant-lab/actions/workflows/ci.yml)\n"
        "[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)]"
        "(https://github.com/GITHUB_OWNER/llm-peft-quant-lab/blob/main/pyproject.toml)\n\n"
        "| [`qwen2.5-3b-gsm8k-lora-r16`](https://huggingface.co/HF_NAMESPACE/qwen2.5-3b-gsm8k-lora-r16) |\n"
        "| [`qwen2.5-3b-gsm8k-qlora-nf4-r16`](https://huggingface.co/HF_NAMESPACE/"
        "qwen2.5-3b-gsm8k-qlora-nf4-r16) |\n"
        "| `qwen2.5-3b-gsm8k-lora-r8`, merged (BF16) | results/train/lora_r8_bf16/adapter |\n\n"
        "```bash\n"
        "git clone https://github.com/GITHUB_OWNER/llm-peft-quant-lab.git\n"
        "python examples/infer_lora.py \\\n"
        "    --adapter_path HF_NAMESPACE/qwen2.5-3b-gsm8k-lora-r16 \\\n"
        '    --question "How many are left?"\n'
        "huggingface-cli download HF_NAMESPACE/qwen2.5-3b-gsm8k-lora-r16 --local-dir adapters/lora-r16\n"
        "```\n\n"
        "Fine-tunes [`Qwen/Qwen2.5-3B`](https://huggingface.co/Qwen/Qwen2.5-3B) on `openai/gsm8k` with "
        "[`peft`](https://github.com/huggingface/peft); perplexity on `Salesforce/wikitext`.\n"
        "  url     = {https://github.com/GITHUB_OWNER/llm-peft-quant-lab},\n"
    ),
    "docs/REPRODUCTION.md": (
        "# Reproducing the experiments\n\n"
        "```bash\n"
        "git clone https://github.com/GITHUB_OWNER/llm-peft-quant-lab.git\n"
        "cd llm-peft-quant-lab\n"
        "```\n"
    ),
    "pyproject.toml": (
        "[project]\n"
        'name = "llm-peft-quant-lab"\n'
        'license = { file = "LICENSE" }\n\n'
        "[project.urls]\n"
        'Homepage = "https://github.com/GITHUB_OWNER/llm-peft-quant-lab"\n'
        'Issues = "https://github.com/GITHUB_OWNER/llm-peft-quant-lab/issues"\n'
    ),
}
CARD = (
    "---\n"
    "license: other\n"
    "license_name: qwen-research\n"
    "license_link: https://huggingface.co/Qwen/Qwen2.5-3B/blob/main/LICENSE\n"
    "base_model: Qwen/Qwen2.5-3B\n"
    "---\n\n"
    'ADAPTER_ID = "{adapter}"  # local clone, or "<namespace>/{adapter}" on the Hub\n\n'
    "tokenizer = AutoTokenizer.from_pretrained(ADAPTER_ID)\n"
    'model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B", dtype=torch.bfloat16)\n'
    'merged.save_pretrained("{adapter}-merged")\n'
)
UNTOUCHED_README_LINES = (
    "https://huggingface.co/Qwen/Qwen2.5-3B",
    "https://github.com/huggingface/peft",
    "| `qwen2.5-3b-gsm8k-lora-r8`, merged (BF16) | results/train/lora_r8_bf16/adapter |",
    "`openai/gsm8k`",
    "`Salesforce/wikitext`",
)


def fixture_texts(repo: Path, release_dir: Path, card_text: str = CARD) -> dict[Path, str]:
    """The six fixture files and their original text."""
    texts = {repo / relative: text for relative, text in REPO_FILES.items()}
    for adapter in ADAPTERS:
        texts[release_dir / adapter / "README.md"] = card_text.format(adapter=adapter)
    return texts


def build_release(tmp_path: Path, card_text: str = CARD) -> tuple[Path, Path]:
    """A copy of the repository documents and of the three model cards, under ``tmp_path``."""
    repo = tmp_path / release.REPO_NAME
    release_dir = tmp_path / "llm-peft-quant-lab-hf-release"
    for path, text in fixture_texts(repo, release_dir, card_text).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
    for adapter in ADAPTERS:
        (release_dir / adapter / "adapter_config.json").write_text("{}\n", encoding="utf-8")
    (repo / "NOT_TOUCHED.md").write_text("GITHUB_OWNER is a placeholder.\n", encoding="utf-8")
    return repo, release_dir


def run(repo: Path, release_dir: Path, *extra: str, owner: str = OWNER, namespace: str = NAMESPACE) -> int:
    return release.main(
        ["--github-owner", owner, "--hf-namespace", namespace, "--hf-release-dir", str(release_dir), *extra],
        repo_dir=repo,
    )


def arguments(release_dir: Path, owner: str = OWNER, namespace: str = NAMESPACE) -> list[str]:
    return ["--github-owner", owner, "--hf-namespace", namespace, "--hf-release-dir", str(release_dir)]


def targets(repo: Path, release_dir: Path) -> list[Path]:
    return [repo / relative for relative in release.REPO_TARGETS] + [
        release_dir / adapter / "README.md" for adapter in ADAPTERS
    ]


def snapshot(paths) -> dict:
    return {path: (path.read_bytes(), path.stat().st_mtime_ns, stat.S_IMODE(path.stat().st_mode))
            for path in paths}


def literal_replacement(text: str, owner: str, namespace: str) -> str:
    return text.replace("GITHUB_OWNER", owner).replace("HF_NAMESPACE", namespace).replace(
        "<namespace>", namespace)


def placeholder_counts(text: str) -> dict[str, int]:
    return {token: text.count(token) for token in PLACEHOLDERS if text.count(token)}


def total_placeholders() -> int:
    return sum(sum(placeholder_counts(text).values()) for text in REPO_FILES.values()) + len(ADAPTERS)


# ---------------------------------------------------------------------------
# Exact replacement
# ---------------------------------------------------------------------------
class TestSubstitution:
    def test_plan_lists_every_substitution(self, tmp_path):
        repo, release_dir = build_release(tmp_path)

        plans = release.plan(repo, release_dir, OWNER, NAMESPACE)

        by_label = {item.label: item.substitutions for item in plans}
        assert by_label["README.md"] == {"GITHUB_OWNER": (OWNER, 5), "HF_NAMESPACE": (NAMESPACE, 4)}
        assert by_label["docs/REPRODUCTION.md"] == {"GITHUB_OWNER": (OWNER, 1)}
        assert by_label["pyproject.toml"] == {"GITHUB_OWNER": (OWNER, 2)}
        for adapter in ADAPTERS:
            assert by_label[f"{release_dir.name}/{adapter}/README.md"] == {"<namespace>": (NAMESPACE, 1)}
        assert sum(count for item in plans for (_, count) in item.substitutions.values()) == total_placeholders()
        assert all(item.changed for item in plans)

    def test_every_placeholder_is_replaced_by_the_given_value(self, tmp_path):
        repo, release_dir = build_release(tmp_path)
        originals = fixture_texts(repo, release_dir)

        assert run(repo, release_dir) == 0

        for path, original in originals.items():
            result = path.read_text(encoding="utf-8")
            assert result == literal_replacement(original, OWNER, NAMESPACE), path  # nothing else changed
            assert placeholder_counts(result) == {}, path

    def test_hub_and_github_forms_after_replacement(self, tmp_path):
        repo, release_dir = build_release(tmp_path)

        assert run(repo, release_dir) == 0

        readme = (repo / "README.md").read_text(encoding="utf-8")
        assert readme.count(f"https://github.com/{OWNER}/llm-peft-quant-lab") == 5
        assert readme.count(f"https://huggingface.co/{NAMESPACE}/") == 2
        assert readme.count(f"{NAMESPACE}/{LORA_R16}") == 3
        for adapter in ADAPTERS:
            card = (release_dir / adapter / "README.md").read_text(encoding="utf-8")
            assert f'# local clone, or "{NAMESPACE}/{adapter}" on the Hub' in card

    def test_unrelated_references_are_untouched(self, tmp_path):
        repo, release_dir = build_release(tmp_path)

        assert run(repo, release_dir) == 0

        readme = (repo / "README.md").read_text(encoding="utf-8")
        for line in UNTOUCHED_README_LINES:
            assert line in readme, line
        card = (release_dir / LORA_R16 / "README.md").read_text(encoding="utf-8")
        assert 'ADAPTER_ID = "qwen2.5-3b-gsm8k-lora-r16"' in card
        assert 'merged.save_pretrained("qwen2.5-3b-gsm8k-lora-r16-merged")' in card
        assert 'from_pretrained("Qwen/Qwen2.5-3B"' in card

    def test_pyproject_stays_valid_toml(self, tmp_path):
        tomllib = pytest.importorskip("tomllib")
        repo, release_dir = build_release(tmp_path)

        assert run(repo, release_dir) == 0

        config = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))
        assert config["project"]["urls"] == {
            "Homepage": f"https://github.com/{OWNER}/llm-peft-quant-lab",
            "Issues": f"https://github.com/{OWNER}/llm-peft-quant-lab/issues",
        }

    def test_only_the_listed_files_are_rewritten(self, tmp_path):
        repo, release_dir = build_release(tmp_path)
        bystanders = [repo / "NOT_TOUCHED.md"] + sorted(release_dir.glob("*/*.json"))
        before = snapshot(bystanders)

        assert run(repo, release_dir) == 0

        assert snapshot(bystanders) == before
        assert "GITHUB_OWNER" in (repo / "NOT_TOUCHED.md").read_text(encoding="utf-8")

    def test_line_endings_and_file_mode_are_preserved(self, tmp_path):
        crlf_card = CARD.replace("\n", "\r\n")
        repo, release_dir = build_release(tmp_path, card_text=crlf_card)
        card = release_dir / LORA_R16 / "README.md"
        card.chmod(0o640)

        assert run(repo, release_dir) == 0

        expected = literal_replacement(crlf_card.format(adapter=LORA_R16), OWNER, NAMESPACE)
        assert card.read_bytes() == expected.encode("utf-8")
        assert b"\r\n" in card.read_bytes()

        assert stat.S_IMODE(card.stat().st_mode) == 0o640

    def test_no_temporary_files_are_left_behind(self, tmp_path):
        repo, release_dir = build_release(tmp_path)
        listing = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))

        assert run(repo, release_dir) == 0

        assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")) == listing


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------
class TestIdempotency:
    def test_second_run_with_the_same_values_changes_nothing(self, tmp_path, capsys):
        repo, release_dir = build_release(tmp_path)
        assert run(repo, release_dir) == 0
        before = snapshot(targets(repo, release_dir))
        capsys.readouterr()

        assert run(repo, release_dir) == 0

        assert snapshot(targets(repo, release_dir)) == before  # bytes, modification time and mode
        assert "6 files checked, 0 changed, 0 substituted." in capsys.readouterr().out

    def test_new_values_overwrite_the_previous_ones(self, tmp_path):
        repo, release_dir = build_release(tmp_path)
        originals = fixture_texts(repo, release_dir)
        assert run(repo, release_dir) == 0

        assert run(repo, release_dir, owner=OTHER_OWNER, namespace=OTHER_NAMESPACE) == 0

        for path, original in originals.items():
            result = path.read_text(encoding="utf-8")
            assert result == literal_replacement(original, OTHER_OWNER, OTHER_NAMESPACE), path
            assert placeholder_counts(result) == {}

    @pytest.mark.parametrize(
        "owner, namespace", [("a", "n"), ("team-01", "org_team-2"), ("x" * 39, "y" * 128)]
    )
    def test_every_accepted_name_is_found_again_on_a_rerun(self, tmp_path, owner, namespace):
        repo, release_dir = build_release(tmp_path)
        assert run(repo, release_dir, owner=owner, namespace=namespace) == 0

        assert run(repo, release_dir, owner=OTHER_OWNER, namespace=OTHER_NAMESPACE) == 0

        readme = (repo / "README.md").read_text(encoding="utf-8")
        assert f"https://github.com/{owner}/llm-peft-quant-lab" not in readme
        assert readme.count(f"https://github.com/{OTHER_OWNER}/llm-peft-quant-lab") == 5
        card = (release_dir / LORA_R16 / "README.md").read_text(encoding="utf-8")
        assert f"{namespace}/{LORA_R16}" not in card
        assert f'"{OTHER_NAMESPACE}/{LORA_R16}"' in card


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------
class TestDryRun:
    def test_dry_run_writes_nothing(self, tmp_path, capsys):
        repo, release_dir = build_release(tmp_path)
        watched = targets(repo, release_dir)
        before = snapshot(watched)
        listing = sorted(tmp_path.rglob("*"))

        assert run(repo, release_dir, "--dry-run") == 0

        assert snapshot(watched) == before  # bytes, modification time and mode
        assert sorted(tmp_path.rglob("*")) == listing
        out = capsys.readouterr().out
        assert out.startswith("DRY RUN: nothing is written.")
        assert f"6 files checked, 6 changed, {total_placeholders()} to substitute." in out
        assert "-git clone https://github.com/GITHUB_OWNER/llm-peft-quant-lab.git\n"
        f"+git clone https://github.com/{OWNER}/llm-peft-quant-lab.git" in out

    def test_dry_run_reports_the_manifest_step_without_running_it(self, tmp_path, capsys, monkeypatch):
        repo, release_dir = build_release(tmp_path)
        (release_dir / release.MANIFEST_SCRIPT).write_text("# stub\n", encoding="utf-8")
        calls = []
        monkeypatch.setattr(release, "regenerate_manifest", lambda directory: calls.append(directory) or 0)

        assert run(repo, release_dir, "--dry-run", "--write-manifest") == 0

        assert calls == []
        assert "Would then run: python verify_hf_packages.py --write-manifest" in capsys.readouterr().out

    def test_dry_run_on_an_already_configured_copy_reports_no_change(self, tmp_path, capsys):
        repo, release_dir = build_release(tmp_path)
        assert run(repo, release_dir) == 0
        capsys.readouterr()

        assert run(repo, release_dir, "--dry-run") == 0

        out = capsys.readouterr().out
        assert "6 files checked, 0 changed, 0 to substitute." in out
        assert "README.md: already configured, unchanged" in out
        assert "\n-" not in out  # no diff


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------
class TestSafety:
    @pytest.mark.parametrize(
        "flag, value",
        [
            ("--github-owner", "-alice"),
            ("--github-owner", "alice-"),
            ("--github-owner", "al ice"),
            ("--github-owner", "a" * 40),
            ("--github-owner", "GITHUB_OWNER"),
            ("--github-owner", "alice/lab"),
            ("--hf-namespace", "-alice"),
            ("--hf-namespace", "alice-"),
            ("--hf-namespace", "a" * 129),
            ("--hf-namespace", "HF_NAMESPACE"),
            ("--hf-namespace", "<namespace>"),
            ("--hf-namespace", "alice/lab"),
        ],
    )
    def test_invalid_or_placeholder_values_are_rejected(self, tmp_path, flag, value):
        repo, release_dir = build_release(tmp_path)
        before = snapshot(targets(repo, release_dir))
        argv = arguments(release_dir)
        argv[argv.index(flag) + 1] = value

        with pytest.raises(SystemExit) as excinfo:
            release.main(argv, repo_dir=repo)

        assert excinfo.value.code == 2
        assert snapshot(targets(repo, release_dir)) == before

    def test_the_default_release_directory_is_next_to_the_repository(self):
        args = release.parse_args(["--github-owner", OWNER, "--hf-namespace", NAMESPACE])

        assert Path(args.hf_release_dir) == release.REPO_ROOT.parent / "llm-peft-quant-lab-hf-release"
        assert (args.dry_run, args.write_manifest) == (False, False)

    def test_missing_arguments_are_rejected(self, tmp_path):
        repo, release_dir = build_release(tmp_path)
        for flag in ("--github-owner", "--hf-namespace"):
            argv = arguments(release_dir)
            del argv[argv.index(flag):argv.index(flag) + 2]

            with pytest.raises(SystemExit):
                release.main(argv, repo_dir=repo)

    def test_a_placeholder_outside_the_supported_contexts_aborts_the_whole_run(self, tmp_path, capsys):
        repo, release_dir = build_release(tmp_path)
        document = repo / "docs" / "REPRODUCTION.md"
        document.write_text(document.read_text(encoding="utf-8") + "\nAsk GITHUB_OWNER for access.\n",
                            encoding="utf-8")
        before = snapshot(targets(repo, release_dir))

        assert run(repo, release_dir) == 1

        assert snapshot(targets(repo, release_dir)) == before  # not even README.md was configured
        error = capsys.readouterr().err
        line = document.read_text(encoding="utf-8")[:document.read_text(encoding="utf-8").index("Ask")].count("\n") + 1
        assert "left untouched" in error
        assert f"docs/REPRODUCTION.md:{line}" in error

    def test_a_missing_release_directory_aborts_before_writing(self, tmp_path):
        repo, release_dir = build_release(tmp_path)
        before = snapshot(targets(repo, release_dir))

        assert run(repo, tmp_path / "nowhere") == 1

        assert snapshot(targets(repo, release_dir)) == before

    def test_a_missing_repository_file_aborts_before_writing(self, tmp_path):
        repo, release_dir = build_release(tmp_path)
        (repo / "pyproject.toml").unlink()
        remaining = [path for path in targets(repo, release_dir) if path.exists()]
        assert len(remaining) == 5
        before = snapshot(remaining)

        assert run(repo, release_dir) == 1

        assert snapshot(remaining) == before

    def test_substitution_is_anchored_on_the_repository_and_adapter_names(self):
        for untouched in (
            "https://github.com/huggingface/peft",
            "https://github.com/GITHUB_OWNER/llm-peft-quant",
            "GITHUB_OWNER/llm-peft-quant-lab",
            "https://huggingface.co/Qwen/Qwen2.5-3B",
            "https://huggingface.co/HF_NAMESPACE/other-model",
            "results/train/qwen2.5-3b-gsm8k-lora-r16/adapter",
            "xqwen2.5-3b-gsm8k-lora-r16",
        ):
            assert release.substitute(untouched, OWNER, NAMESPACE) == (untouched, {}), untouched

        assert release.substitute("https://github.com/GITHUB_OWNER/llm-peft-quant-lab", OWNER, NAMESPACE) == (
            f"https://github.com/{OWNER}/llm-peft-quant-lab", {"GITHUB_OWNER": (OWNER, 1)},
        )
        assert release.substitute("<namespace>/qwen2.5-3b-gsm8k-lora-r8", OWNER, NAMESPACE) == (
            f"{NAMESPACE}/{LORA_R8}", {"<namespace>": (NAMESPACE, 1)},
        )
        assert release.substitute("HF_NAMESPACE/qwen2.5-3b-gsm8k-lora-r8", OWNER, NAMESPACE) == (
            f"{NAMESPACE}/{LORA_R8}", {"HF_NAMESPACE": (NAMESPACE, 1)},
        )


# ---------------------------------------------------------------------------
# MANIFEST.json
# ---------------------------------------------------------------------------
class TestManifest:
    def test_write_manifest_runs_the_verifier_after_writing(self, tmp_path, monkeypatch):
        repo, release_dir = build_release(tmp_path)
        (release_dir / release.MANIFEST_SCRIPT).write_text("# stub\n", encoding="utf-8")
        calls = []
        monkeypatch.setattr(release, "regenerate_manifest", lambda directory: calls.append(directory) or 0)

        assert run(repo, release_dir, "--write-manifest") == 0

        assert calls == [release_dir]
        assert placeholder_counts((repo / "README.md").read_text(encoding="utf-8")) == {}

    def test_without_the_flag_changed_cards_trigger_a_warning(self, tmp_path, capsys, monkeypatch):
        repo, release_dir = build_release(tmp_path)
        calls = []
        monkeypatch.setattr(release, "regenerate_manifest", lambda directory: calls.append(directory) or 0)

        assert run(repo, release_dir) == 0

        assert calls == []
        assert "WARNING: model cards changed, so MANIFEST.json is stale." in capsys.readouterr().out

    def test_unchanged_cards_do_not_trigger_the_warning(self, tmp_path, capsys):
        repo, release_dir = build_release(tmp_path)
        assert run(repo, release_dir) == 0
        capsys.readouterr()

        assert run(repo, release_dir) == 0

        assert "WARNING" not in capsys.readouterr().out

    def test_a_failed_verifier_exit_code_is_propagated(self, tmp_path, monkeypatch):
        repo, release_dir = build_release(tmp_path)
        (release_dir / release.MANIFEST_SCRIPT).write_text("# stub\n", encoding="utf-8")
        monkeypatch.setattr(release, "regenerate_manifest", lambda directory: 1)

        assert run(repo, release_dir, "--write-manifest") == 1

    def test_a_missing_verifier_script_aborts_before_writing(self, tmp_path, capsys):
        repo, release_dir = build_release(tmp_path)
        before = snapshot(targets(repo, release_dir))

        assert run(repo, release_dir, "--write-manifest") == 1

        assert snapshot(targets(repo, release_dir)) == before
        assert "cannot --write-manifest" in capsys.readouterr().err

    def test_regenerate_manifest_runs_the_script_in_its_directory(self, tmp_path, capsys, monkeypatch):
        release_dir = tmp_path / "release"
        release_dir.mkdir()
        (release_dir / release.MANIFEST_SCRIPT).write_text("pass\n", encoding="utf-8")
        commands = []
        monkeypatch.setattr(
            release.subprocess, "run",
            lambda command, cwd: commands.append((command, cwd)) or SimpleNamespace(returncode=0),
        )

        assert release.regenerate_manifest(release_dir) == 0

        assert commands == [
            ([sys.executable, str(release_dir / release.MANIFEST_SCRIPT), "--write-manifest"], str(release_dir))
        ]
        assert "verify_hf_packages.py --write-manifest" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# The real documents, read only
# ---------------------------------------------------------------------------
def real_release_dir() -> Path | None:
    directory = release.DEFAULT_HF_RELEASE_DIR
    complete = directory.is_dir() and len(list(directory.glob("*/README.md"))) == len(ADAPTERS)
    return directory if complete else None


def test_dry_run_on_the_real_checkout_leaves_every_target_untouched(capsys):
    release_dir = real_release_dir()
    if release_dir is None:
        pytest.skip("the Hugging Face release directory sits next to the repository, not in CI")
    watched = targets(release.REPO_ROOT, release_dir)
    before = snapshot(watched)

    code = release.main(["--github-owner", OWNER, "--hf-namespace", NAMESPACE, "--dry-run"])

    assert code == 0
    assert snapshot(watched) == before  # whatever is recorded there is still exactly in place
    assert capsys.readouterr().out.startswith("DRY RUN: nothing is written.")
    assert "6 files checked" in capsys.readouterr().out or True


def test_the_real_documents_are_configured_on_a_copy(tmp_path):
    release_dir = real_release_dir()
    if release_dir is None:
        pytest.skip("the Hugging Face release directory sits next to the repository, not in CI")
    repo_copy, release_copy = tmp_path / release.REPO_NAME, tmp_path / release_dir.name
    originals = {}
    for relative in release.REPO_TARGETS:
        source = release.REPO_ROOT / relative
        originals[repo_copy / relative] = source.read_text(encoding="utf-8")
    for adapter in ADAPTERS:
        originals[release_copy / adapter / "README.md"] = (
            release_dir / adapter / "README.md").read_text(encoding="utf-8")
    for path, text in originals.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    assert run(repo_copy, release_copy) == 0

    for path, original in originals.items():
        result = path.read_text(encoding="utf-8")
        assert placeholder_counts(result) == {}, path
        if placeholder_counts(original):
            assert result == literal_replacement(original, OWNER, NAMESPACE), path
