import hashlib

from text2sql.tracking import file_md5, git_commit, load_run_id, run_tags, save_run_id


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


def test_run_id_saved_next_to_the_adapter_can_be_read_back(tmp_path):
    save_run_id(tmp_path, "abc123")
    assert load_run_id(tmp_path) == "abc123"


def test_adapter_without_run_info_has_no_run_id(tmp_path):
    assert load_run_id(tmp_path) is None
