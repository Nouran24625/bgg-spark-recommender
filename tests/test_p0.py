"""P0 tests on toy files: config paths, missing-file error, staging, CSV quoting."""

import pytest

from bggrec import env
from bggrec.config import get_paths, load_config
from bggrec.spark import build_spark

REVIEWS = 'idx,user,rating,comment,ID,name\n0,alice,8.5,"Great, but long",13,Catan\n1,bob,7,"line one\nline two",13,Catan\n'
GAMES = 'id,primary,description,boardgamecategory\n13,Catan,"Trade ""wood"" and\nbuild, roads","[\'Economic\', \'Negotiation\']"\n'


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("BGG_DATA_ROOT", str(tmp_path / "drive" / "bgg"))
    monkeypatch.setenv("BGG_LOCAL_ROOT", str(tmp_path / "local"))
    c = load_config()
    c["spark"].update(checkpoint_dir=str(tmp_path / "ckpt"), local_dir=str(tmp_path / "sparktmp"),
                      driver_memory="1g", shuffle_partitions=2)
    return c


def write_raw(paths):
    paths.raw_dir.mkdir(parents=True)
    paths.raw_files["reviews"].write_text(REVIEWS)
    paths.raw_files["games"].write_text(GAMES)


def test_missing_files_fail_early(cfg):
    paths = get_paths(cfg)
    with pytest.raises(FileNotFoundError, match="Data folder not found"):
        env.check_raw_files(paths)
    paths.raw_dir.mkdir(parents=True)
    paths.raw_files["games"].write_text(GAMES)
    with pytest.raises(FileNotFoundError, match="bgg-26m-reviews.csv"):
        env.check_raw_files(paths)


def test_stage_and_peek(cfg):
    paths = get_paths(cfg)
    write_raw(paths)
    env.ensure_output_dirs(paths)
    assert paths.parquet_dir.is_dir() and paths.results_dir.is_dir()
    local = env.stage_raw_to_local(paths)
    assert local["reviews"].read_text() == REVIEWS
    env.stage_raw_to_local(paths)  # second call skips the copy

    spark = build_spark(cfg)
    assert spark.conf.get("spark.serializer").endswith("KryoSerializer")
    assert spark.sparkContext.getCheckpointDir() is not None

    reviews = env.peek_csv(spark, local["reviews"])
    assert reviews.columns == ["idx", "user", "rating", "comment", "ID", "name"]
    rows = reviews.collect()
    assert len(rows) == 2 and rows[1]["comment"] == "line one\nline two"

    games = env.peek_csv(spark, local["games"])
    g = games.collect()
    assert len(g) == 1
    assert g[0]["description"] == 'Trade "wood" and\nbuild, roads'
    assert g[0]["boardgamecategory"] == "['Economic', 'Negotiation']"
