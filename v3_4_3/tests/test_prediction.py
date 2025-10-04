from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

COMMON_DATA_DIR = Path("..", "..", "common", "data")
PREDICTION_DIR = COMMON_DATA_DIR / "prediction"
DATA_DIR = Path("..", "data")
PREPROCESSED_DIR = DATA_DIR / "01_preprocessed"


@pytest.fixture(scope="session")
def population():
    print("Loading population data...")
    return pd.read_csv(PREDICTION_DIR / "population.csv", sep="\t")


def test_peds(population):
    df = pd.read_csv(PREPROCESSED_DIR / "peds_prediction.csv", sep="\t")
    not_exist_ids = set(population["horse_id"]) - set(df["horse_id"])
    assert len(not_exist_ids) == 0, f"血統が存在しない馬がいます: {not_exist_ids}"
    assert df["horse_id"].is_unique, "馬IDが重複しています"


def test_horse_results(population):
    df = pd.read_csv(PREPROCESSED_DIR / "horse_results_prediction.csv", sep="\t")
    not_exist_ids = set(population["horse_id"]) - set(df["horse_id"])
    not_exist_rate = len(not_exist_ids) / len(set(population["horse_id"]))
    assert not_exist_rate < 0.1, f"過去成績が存在しない馬が多すぎます: {not_exist_ids}"
    # 馬の過去成績はhorse_idとdateで一意であるはず
    assert (
        df[["horse_id", "date"]].duplicated().sum() == 0
    ), "馬の過去成績が重複しています"


def test_jockey_leading():
    df = pd.read_csv(PREPROCESSED_DIR / "jockey_leading.csv", sep="\t")
    # jockey_idと年の組み合わせで一意であるはず
    assert df[["jockey_id", "year"]].duplicated().sum() == 0, "重複が存在します。"
    # リーディングテーブルは前年の成績を使用する
    assert (
        df["year"].max() >= datetime.now().year - 1
    ), "前年までの過去成績が取得できていません。"


def test_trainer_leading():
    df = pd.read_csv(PREPROCESSED_DIR / "trainer_leading.csv", sep="\t")
    # trainer_idと年の組み合わせで一意であるはず
    assert df[["trainer_id", "year"]].duplicated().sum() == 0, "重複が存在します。"
    # リーディングテーブルは前年の成績を使用する
    assert (
        df["year"].max() >= datetime.now().year - 1
    ), "前年までの過去成績が取得できていません。"


def test_sire_leading():
    df = pd.read_csv(PREPROCESSED_DIR / "sire_leading.csv", sep="\t")
    # sireはrace_typeごとに行を分割している
    assert (
        df[["sire_id", "year", "race_type"]].duplicated().sum() == 0
    ), "重複が存在します。"
    # リーディングテーブルは前年の成績を使用する
    assert (
        df["year"].max() >= datetime.now().year - 1
    ), "前年までの過去成績が取得できていません。"
