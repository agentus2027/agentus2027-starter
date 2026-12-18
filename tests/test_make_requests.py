"""scripts/make_requests.py: validation-style requests from the train package, no routing labels."""
import json

import fakepkg
import make_requests as mr


def _train_with_modalities(tmp_path):
    t = fakepkg.make_train(tmp_path / "src")
    recs = [json.loads(x) for x in (t / "instructions.jsonl").read_text().splitlines()]
    (t / "volumes").mkdir()
    for i in range(30):
        recs.append({"request_id": f"train_{100 + i:06d}", "case_id": f"case_{100 + i:06d}",
                     "instruction": "Outline the toy organ.", "input": {"path": "images/img_000001.png",
                                                                        "modality": "image"},
                     "gold_task_id": "seg_toy", "category": "in_scope"})
    (t / "volumes" / "vol_000004.nii.gz").write_bytes(b"nii")
    recs.append({"request_id": "train_000200", "case_id": "case_000200", "instruction": "Segment the volume.",
                 "input": {"path": "volumes/vol_000004.nii.gz", "modality": "volume_3d"},
                 "gold_task_id": "seg_toy", "category": "in_scope"})
    recs.append({"request_id": "train_000201", "case_id": "case_000201", "instruction": "Segment the loop.",
                 "input": {"path": "videos/vid_000003.npz", "modality": "video"},
                 "gold_task_id": "seg_toy", "category": "in_scope"})
    (t / "instructions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return t


def test_requests_have_no_gold_and_cover_every_modality(tmp_path):
    src = _train_with_modalities(tmp_path)
    out = tmp_path / "examples" / "train_requests"
    assert mr.main(["--from", str(src), "-n", "8", "--out", str(out)]) == 0
    reqs = [json.loads(x) for x in (out / "requests.jsonl").read_text().splitlines()]
    assert len(reqs) == 8
    assert all(set(r) == {"request_id", "instruction", "input"} for r in reqs)
    assert {r["input"]["modality"] for r in reqs} == {"image", "video", "volume_3d"}
    assert all((out / r["input"]["path"]).is_file() for r in reqs)
    assert (out / "tasks.json").is_file()
    assert sorted(p.name for p in out.iterdir()) == ["images", "requests.jsonl", "tasks.json", "videos", "volumes"]
    gold = [json.loads(x) for x in (out.parent / "train_requests.gold_routes.jsonl").read_text().splitlines()]
    assert [g["request_id"] for g in gold] == [r["request_id"] for r in reqs]
    assert all("gold_task_id" in g for g in gold)
    # deterministic
    first = (out / "requests.jsonl").read_text()
    assert mr.main(["--from", str(src), "-n", "8", "--out", str(out)]) == 0
    assert (out / "requests.jsonl").read_text() == first


def test_requests_run_through_the_baseline(tmp_path):
    import pytest
    pytest.importorskip("PIL")
    from baseline import agent
    src = fakepkg.make_train(tmp_path / "src")
    out = tmp_path / "req"
    assert mr.main(["--from", str(src), "-n", "5", "--out", str(out)]) == 0  # n capped at the 2 requests
    assert agent.main(["route", "--input", str(out), "--output", str(tmp_path / "run")]) == 0
    assert len((tmp_path / "run" / "routing.jsonl").read_text().splitlines()) == 2


def test_cases_file_selects_case_ids_and_paths_with_optional_out_of_scope(tmp_path):
    src = _train_with_modalities(tmp_path)
    recs = mr.load(src / "instructions.jsonl")
    target = recs[0]
    companion = dict(target, request_id="train_999998", case_id="case_999998",
                     instruction="This request is out of scope.", gold_task_id="out_of_scope", category="out_of_scope")
    recs.append(companion)
    (src / "instructions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    cases = tmp_path / "cases.txt"
    cases.write_text(f"{target['case_id']}\nvolumes/vol_000004.nii.gz\n")
    out = tmp_path / "selected"
    assert mr.main(["--from", str(src), "--cases-file", str(cases), "--out", str(out)]) == 0
    selected = mr.load(out / "requests.jsonl")
    assert [r["request_id"] for r in selected] == [target["request_id"], "train_000200"]
    assert mr.main(["--from", str(src), "--cases-file", str(cases), "--include-out-of-scope",
                    "--out", str(out)]) == 0
    selected = mr.load(out / "requests.jsonl")
    assert [r["request_id"] for r in selected] == [target["request_id"], "train_000200", "train_999998"]


def test_all_keeps_every_request(tmp_path):
    src = _train_with_modalities(tmp_path)
    out = tmp_path / "all"
    assert mr.main(["--from", str(src), "--all", "--out", str(out)]) == 0
    assert len(mr.load(out / "requests.jsonl")) == len(mr.load(src / "instructions.jsonl"))


def test_unicode_line_separators_in_instructions(tmp_path):
    """U+2028 / U+0085 inside an instruction do not split the record in any data script."""
    import check_data
    import download_data
    src = fakepkg.make_train(tmp_path / "data")
    path = src / "instructions.jsonl"
    recs = mr.load(path)
    recs[0]["instruction"] = "Outline\u2028the\u0085toy\u2029organ."
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    assert mr.load(path) == recs
    assert [r for _, r in check_data._jsonl(path)] == recs
    splits = json.loads(download_data.write_official_splits(tmp_path / "data").read_text())
    assert splits["train"]["case_ids"] == ["case_000001"]
    val = fakepkg.make_val_inputs(tmp_path / "data")
    req = dict(recs[0], request_id="val_000000")  # still carries routing labels: they must be stripped
    (val / "requests.jsonl").write_text(json.dumps(req, ensure_ascii=False) + "\n", encoding="utf-8")
    assert download_data._strip_val_requests(val)
    assert mr.load(val / "requests.jsonl") == [{k: req[k] for k in mr.KEEP}]


def test_missing_train_package(tmp_path):
    assert mr.main(["--from", str(tmp_path / "nope")]) == 2
