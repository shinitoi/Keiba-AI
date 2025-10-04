import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.append(str(Path(__file__).parent.parent))
from src.evaluation import Evaluator, is_hit

DATA_DIR = Path("..", "data")
TRAIN_DIR = DATA_DIR / "03_train"
PREPROCESSED_DIR = DATA_DIR / "01_preprocessed"


# シミュレーション用データに対するテスト
@pytest.fixture(scope="session")
def evaluation_df():
    return pd.read_csv(TRAIN_DIR / "evaluation.csv", sep="\t")


def test_evaluation_df(evaluation_df):
    duplicates = evaluation_df[["race_id", "umaban"]].duplicated().sum()
    assert duplicates == 0, f"evaluation.csvに重複が存在します: {duplicates}件"


def test_return_tables(evaluation_df):
    return_tables = pd.read_pickle(PREPROCESSED_DIR / "return_tables.pickle")

    # シミュレーション期間の払い戻しテーブルがすべて取得できているか
    missing_race_ids = set(evaluation_df["race_id"]) - set(return_tables["race_id"])
    assert (
        len(missing_race_ids) == 0
    ), f"return_tables.pickleに存在しないrace_idがあります: {missing_race_ids}"

    # 単勝, 複勝, 馬連, ワイド, 馬単, 三連複, 三連単の7種類あるはず
    race_bet_types_count = return_tables.groupby("race_id")["bet_type"].nunique()
    incomplete_races = race_bet_types_count[race_bet_types_count < 7]
    assert (
        len(incomplete_races) == 0
    ), f"一部の馬券種が欠けているrace_idがあります: {incomplete_races.index.tolist()[:10]}..."


# is_hit()に対するテスト
@pytest.mark.parametrize(
    "bet_type, umaban, win_umaban, expected",
    [
        ("単勝", [3], [3], True),
        ("単勝", [3], [5], False),
        ("複勝", [2], [2], True),
        ("複勝", [2], [7], False),
        ("馬連", [1, 3], [1, 3], True),
        ("馬連", [1, 3], [3, 1], True),
        ("馬連", [1, 3], [2, 5], False),
        ("馬連", [1, 3], [1, 5], False),
        ("ワイド", [2, 4], [2, 4], True),
        ("ワイド", [2, 4], [4, 2], True),
        ("ワイド", [2, 4], [1, 6], False),
        ("馬単", [1, 3], [1, 3], True),
        ("馬単", [1, 3], [3, 1], False),
        ("馬単", [1, 3], [2, 5], False),
        ("三連複", [1, 2, 5], [1, 2, 5], True),
        ("三連複", [1, 2, 5], [5, 1, 2], True),
        ("三連複", [1, 2, 5], [1, 3, 4], False),
        ("三連複", [1, 2, 5], [1, 2, 7], False),
        ("三連単", [1, 3, 7], [1, 3, 7], True),
        ("三連単", [1, 3, 7], [7, 1, 3], False),
        ("三連単", [1, 3, 7], [2, 4, 6], False),
    ],
)
def test_is_hit(bet_type, umaban, win_umaban, expected):
    result = is_hit(bet_type, umaban, win_umaban)
    assert result is expected


@pytest.mark.parametrize(
    "bet_type, umaban, win_umaban, expected_error",
    [
        ("馬連", [1, 2], [3], "umaban and win_umaban must have the same length"),
        (
            "三連複",
            [1, 2, 3],
            [1, 2],
            "umaban and win_umaban must have the same length",
        ),
        ("馬単", [1], [1, 2, 3], "umaban and win_umaban must have the same length"),
        ("無効な馬券", [1], [1], "Invalid bet_type"),
        ("単勝", [], [1], "umaban and win_umaban cannot be empty"),
        ("複勝", [1], [], "umaban and win_umaban cannot be empty"),
        ("馬連", [], [], "umaban and win_umaban cannot be empty"),
    ],
)
def test_is_hit_errors(bet_type, umaban, win_umaban, expected_error):
    with pytest.raises(ValueError, match=expected_error):
        is_hit(bet_type, umaban, win_umaban)


# calculate_payoff_per_race()に対するテスト
@pytest.fixture
def setup_evaluator(tmp_path):
    """evaluatorのセットアップ"""
    # テスト用のreturn_tables
    return_tables = pd.DataFrame(
        [
            ("R001", "単勝", [1], 200),
            ("R001", "複勝", [1], 120),
            ("R001", "馬連", [1, 2], 800),
            ("R001", "ワイド", [1, 2], 300),
            ("R001", "馬単", [1, 2], 1200),
            ("R001", "三連複", [1, 2, 3], 2500),
            ("R001", "三連単", [1, 2, 3], 15000),
            ("R002", "単勝", [2], 300),
            ("R002", "複勝", [2], 150),
            ("R002", "馬連", [2, 3], 1000),
            ("R002", "ワイド", [2, 3], 400),
            ("R002", "馬単", [2, 3], 1500),
            ("R002", "三連複", [2, 3, 4], 3000),
            ("R002", "三連単", [2, 3, 4], 18000),
            ("R003", "単勝", [3], 450),
            ("R003", "複勝", [3], 180),
            ("R003", "馬連", [3, 1], 1200),
            ("R003", "馬単", [3, 1], 2000),
            ("R004", "単勝", [1], 250),
            ("R004", "複勝", [1], 140),
            ("R004", "馬連", [1, 4], 900),
            ("R004", "馬単", [1, 4], 1800),
        ],
        columns=["race_id", "bet_type", "win_umaban", "return"],
    )

    # テスト用のevaluation_df
    evaluation_df = pd.DataFrame(
        {
            "race_id": ["R001", "R002"],
            "umaban": [1, 2],
            "pred": [0.5, 0.3],
            "tansho_odds": [2.0, 3.0],
        }
    )

    # tmp_pathを使用してファイル保存
    return_tables_path = tmp_path / "return_tables.pickle"
    return_tables.to_pickle(return_tables_path)

    evaluation_path = tmp_path / "evaluation.csv"
    evaluation_df.to_csv(evaluation_path, sep="\t", index=False)

    # Evaluatorインスタンス作成
    evaluator = Evaluator(
        return_tables_filepath=return_tables_path,
        train_dir=tmp_path,
        evaluation_filename="evaluation.csv",
        output_dir=tmp_path,
    )
    return evaluator


def test_calculate_payoff(setup_evaluator):
    """
    レースごとの払い戻し金額が正しく計算されるか
    """
    evaluator = setup_evaluator
    bet_df = pd.DataFrame(
        [
            ("R001", "単勝", [1], 100),  # 的中
            ("R001", "複勝", [1], 100),  # 的中
            ("R001", "単勝", [2], 100),  # 不的中
            ("R001", "馬連", [1, 2], 200),  # 的中
            ("R001", "ワイド", [1, 2], 200),  # 的中
            ("R001", "馬単", [1, 2], 300),  # 的中
            ("R001", "三連複", [1, 2, 3], 400),  # 的中
            ("R002", "単勝", [2], 200),  # 的中
            ("R002", "複勝", [2], 100),  # 的中
            ("R002", "単勝", [1], 200),  # 不的中
            ("R002", "馬連", [2, 3], 300),  # 的中
            ("R002", "ワイド", [2, 3], 200),  # 的中
            ("R002", "馬単", [2, 3], 400),  # 的中
            ("R002", "三連単", [2, 3, 4], 500),  # 的中
            ("R003", "単勝", [3], 200),  # 的中
            ("R003", "複勝", [2], 100),  # 不的中
            ("R003", "馬連", [3, 1], 200),  # 的中
            ("R003", "馬単", [1, 3], 300),  # 不的中
        ],
        columns=["race_id", "bet_type", "umaban", "amount"],
    )

    result = evaluator.calculate_payoff_per_race(bet_df)

    # R001の期待値計算
    # 単勝的中: 200*100/100 = 200
    # 複勝的中: 120*100/100 = 120
    # 馬連的中: 800*200/100 = 1600
    # ワイド的中: 300*200/100 = 600
    # 馬単的中: 1200*300/100 = 3600
    # 三連複的中: 2500*400/100 = 10000
    expected_r001 = 200 + 120 + 0 + 1600 + 600 + 3600 + 10000

    # R002の期待値計算
    # 単勝的中: 300*200/100 = 600
    # 複勝的中: 150*100/100 = 150
    # 馬連的中: 1000*300/100 = 3000
    # ワイド的中: 400*200/100 = 800
    # 馬単的中: 1500*400/100 = 6000
    # 三連単的中: 18000*500/100 = 90000
    expected_r002 = 600 + 150 + 0 + 3000 + 800 + 6000 + 90000

    # R003の期待値計算
    # 単勝的中: 450*200/100 = 900
    # 馬連的中: 1200*200/100 = 2400
    expected_r003 = 900 + 0 + 2400 + 0

    assert result.loc["R001"] == expected_r001
    assert result.loc["R002"] == expected_r002
    assert result.loc["R003"] == expected_r003


def test_calculate_payoff_empty_bet_df(setup_evaluator):
    """
    bet_dfが空の場合
    """
    evaluator = setup_evaluator
    # 空のDataFrameを作成
    bet_df = pd.DataFrame(columns=["race_id", "bet_type", "umaban", "amount"])

    result = evaluator.calculate_payoff_per_race(bet_df)

    # 空のSeriesが返されることを確認
    assert isinstance(result, pd.Series)
    assert len(result) == 0
