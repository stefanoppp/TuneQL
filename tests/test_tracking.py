import hashlib

from text2sql.tracking import file_md5, git_commit, run_tags


def test_file_md5_matches_hashlib(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text('{"a": 1}\n')
    assert file_md5(path) == hashlib.md5(b'{"a": 1}\n').hexdigest()


def test_git_commit_is_a_full_hash():
    commit = git_commit()
    assert len(commit) == 40
    int(commit, 16)  # raises if not hexadecimal


def test_run_tags_include_code_data_and_prompt_versions(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text("x\n")
    tags = run_tags(path, prompt_version="v1")
    assert set(tags) == {"git_commit", "git_dirty", "data_version", "prompt_version"}
    assert tags["prompt_version"] == "v1"
