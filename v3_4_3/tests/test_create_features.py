from pathlib import Path

import pandas as pd
import pytest

CURRENT_DIR = Path(__file__).parent
DATA_DIR = CURRENT_DIR / ".." / "data"
POPULATION_DIR = DATA_DIR / "00_population"
PREPROCESSED_DIR = DATA_DIR / "01_preprocessed"
FEATURES_DIR = DATA_DIR / "02_features"


def write_missing_data(missing_pairs, filename, columns) -> bool:
    """不足データをファイルに書き出すヘルパー関数"""
    if len(missing_pairs) > 0:
        missing_df = pd.DataFrame(list(missing_pairs), columns=columns)
        missing_df.to_csv(filename, sep="\t", index=False)
        print(f"不足している{columns}の組み合わせを {filename} に書き出しました")
    return len(missing_pairs) == 0


@pytest.fixture(scope="session")
def population():
    return pd.read_csv(POPULATION_DIR / "population.csv", sep="\t")


@pytest.fixture(scope="session")
def results():
    return pd.read_csv(PREPROCESSED_DIR / "results.csv", sep="\t")


def test_results(results):
    # race_id, horse_idで一意であるはず
    assert (
        results[["race_id", "horse_id"]].duplicated().sum() == 0
    ), "race_id, horse_idの組み合わせが重複しています"


def test_horse_results(population, results):
    df = pd.read_csv(PREPROCESSED_DIR / "horse_results.csv", sep="\t")

    # 出走が取り消された馬もいるのでresultsに存在する馬に絞る
    filtered_population = population.merge(
        results[["race_id", "horse_id"]],
        on=["race_id", "horse_id"],
        how="inner",
    )
    # 新馬戦であっても、過去のレース結果取得時点では「馬の過去成績」として存在するはず
    population_pairs = set(
        zip(filtered_population["horse_id"], filtered_population["date"])
    )
    horse_results_pairs = set(zip(df["horse_id"], df["date"]))
    not_exist_pairs = population_pairs - horse_results_pairs

    # 不足している組み合わせの検証（不足があればファイルに書き出し）
    assert write_missing_data(
        missing_pairs=not_exist_pairs,
        filename="missing_horse_results.csv",
        columns=["horse_id", "date"],
    ), f"不足している(horse_id, date)の組み合わせがあります: {list(not_exist_pairs)[:10]}"

    # horse_id, dateで一意であるはず
    assert (
        df[["horse_id", "date"]].duplicated().sum() == 0
    ), "horse_id, dateの組み合わせが重複しています"


def test_race_info(population):
    df = pd.read_csv(PREPROCESSED_DIR / "race_info.csv", sep="\t")

    # populationに存在する(race_id, date)の組み合わせが、race_infoにも全て含まれている
    population_pairs = set(zip(population["race_id"], population["date"]))
    race_info_pairs = set(zip(df["race_id"], df["date"]))
    not_exist_pairs = population_pairs - race_info_pairs
    assert write_missing_data(
        missing_pairs=not_exist_pairs,
        filename="missing_race_info.csv",
        columns=["race_id", "date"],
    ), f"不足している(race_id, date)の組み合わせがあります: {list(not_exist_pairs)[:10]}"

    # race_idでの重複チェック
    assert df["race_id"].duplicated().sum() == 0, "race_idが重複しています"


def test_jockey_leading(population):
    df = pd.read_csv(PREPROCESSED_DIR / "jockey_leading.csv", sep="\t")

    # populationに含まれる年について、前年分のデータが含まれているか
    population_years = pd.to_datetime(population["date"]).dt.year.unique()
    required_years = set(population_years - 1)  # 前年
    available_years = set(df["year"].unique())
    missing_years = required_years - available_years
    assert (
        len(missing_years) == 0
    ), f"前年分のjockey_leadingデータが不足しています: {missing_years}"

    # jockey_id, yearでの重複チェック
    assert (
        df[["jockey_id", "year"]].duplicated().sum() == 0
    ), "jockey_id, yearの組み合わせが重複しています"


def test_trainer_leading(population):
    df = pd.read_csv(PREPROCESSED_DIR / "trainer_leading.csv", sep="\t")

    # populationに含まれる年について、前年分のデータが含まれているか
    population_years = pd.to_datetime(population["date"]).dt.year.unique()
    required_years = set(population_years - 1)  # 前年
    available_years = set(df["year"].unique())
    missing_years = required_years - available_years
    assert (
        len(missing_years) == 0
    ), f"前年分のtrainer_leadingデータが不足しています: {missing_years}"

    # trainer_id, yearでの重複チェック
    assert (
        df[["trainer_id", "year"]].duplicated().sum() == 0
    ), "trainer_id, yearの組み合わせが重複しています"


def test_sire_leading(population):
    df = pd.read_csv(PREPROCESSED_DIR / "sire_leading.csv", sep="\t")

    # populationに含まれる年について、前年分のデータが含まれているか
    population_years = pd.to_datetime(population["date"]).dt.year.unique()
    required_years = set(population_years - 1)  # 前年
    available_years = set(df["year"].unique())
    missing_years = required_years - available_years
    assert (
        len(missing_years) == 0
    ), f"前年分のsire_leadingデータが不足しています: {missing_years}"

    # sire_id, year, race_typeでの重複チェック
    assert (
        df[["sire_id", "year", "race_type"]].duplicated().sum() == 0
    ), "sire_id, year, race_typeの組み合わせが重複しています"


def test_peds(population):
    df = pd.read_csv(PREPROCESSED_DIR / "peds.csv", sep="\t")

    # populationに含まれるhorse_idが、pedsにも全て含まれている
    population_horse_ids = set(population["horse_id"])
    peds_horse_ids = set(df["horse_id"])
    not_exist_ids = population_horse_ids - peds_horse_ids
    assert write_missing_data(
        missing_pairs=not_exist_ids,
        filename="missing_peds.csv",
        columns=["horse_id"],
    ), f"不足しているhorse_idがあります: {list(not_exist_ids)[:10]}"

    # horse_idでの重複チェック
    assert df["horse_id"].duplicated().sum() == 0, "horse_idが重複しています"


def test_features(population, results):
    df = pd.read_csv(FEATURES_DIR / "features.csv", sep="\t")

    # resultsに含まれる(race_id, horse_id)の組み合わせが、featuresにも全て含まれている
    results_pairs = set(zip(results["race_id"], results["horse_id"]))
    features_pairs = set(zip(df["race_id"], df["horse_id"]))
    not_exist_pairs = results_pairs - features_pairs
    assert (
        len(not_exist_pairs) == 0
    ), f"不足している(race_id, horse_id)の組み合わせがあります: {not_exist_pairs}"

    # 「全て欠損値」のカラムが存在しない
    all_null_columns = []
    for col in df.columns:
        if df[col].isnull().all():
            all_null_columns.append(col)
    assert (
        len(all_null_columns) == 0
    ), f"全て欠損値のカラムが存在します: {all_null_columns}"

    # 「全て0」のカラムが存在しない（数値カラムのみ）
    numeric_columns = df.select_dtypes(include=["number"]).columns
    all_zero_columns = []
    for col in numeric_columns:
        if (df[col] == 0).all():
            all_zero_columns.append(col)
    assert len(all_zero_columns) == 0, f"全て0のカラムが存在します: {all_zero_columns}"

    # race_id, horse_idでの重複チェック
    assert (
        df[["race_id", "horse_id"]].duplicated().sum() == 0
    ), "race_id, horse_idの組み合わせが重複しています"
