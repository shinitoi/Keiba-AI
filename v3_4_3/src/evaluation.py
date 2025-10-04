import math
from collections import defaultdict
from pathlib import Path
from pprint import pprint

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from tqdm.auto import tqdm

sns.set()

DATA_DIR = Path("..", "data")
PREPROCESSED_DIR = DATA_DIR / "01_preprocessed"
TRAIN_DIR = DATA_DIR / "03_train"
OUTPUT_DIR = DATA_DIR / "04_evaluation"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
JRA_ODDS_DIR = Path("..", "..", "jra_odds")
ODDS_SOURCES = {
    "jravan": JRA_ODDS_DIR / "by_jravan" / "data" / "table",
    "scraping": JRA_ODDS_DIR / "by_scraping" / "data" / "table",
}


def plot_calibration(
    df: pd.DataFrame,
    pred_col: str = "pred",
    target_col: str = "target",
    n_bins: int = 20,
    strategy: str = "quantile",
):
    brier_score = brier_score_loss(df[target_col], df[pred_col])
    prob_true, prob_pred = calibration_curve(
        df[target_col], df[pred_col], n_bins=n_bins, strategy=strategy
    )
    plt.plot(
        prob_pred,
        prob_true,
        marker="o",
        label=f"Model (Brier score: {brier_score:.5f})",
    )
    plt.plot(
        [0.001, 1],
        [0.001, 1],
        linestyle="--",
        color="black",
        label="Perfectly calibrated",
    )
    plt.xlabel("Predicted probability")
    plt.ylabel("True probability")
    plt.title("Calibration plot")
    if strategy == "quantile":
        plt.xscale("log")
        plt.yscale("log")
    plt.legend()
    plt.show()


def is_hit(
    bet_type: str,
    umaban: list[int],
    win_umaban: list[int],
) -> bool:
    """
    馬券種に応じた的中判定を行う関数

    Parameters
    ----------
    bet_type : str
        馬券種('単勝', '複勝', '馬連', 'ワイド', '馬単', '三連複', '三連単')
    umaban : list[int]
        購入した馬券の馬番リスト
    win_umaban : list[int]
        実際に的中した馬番リスト

    Returns
    -------
    bool
        的中した場合はTrue、そうでない場合はFalse
    """
    if len(umaban) == 0 or len(win_umaban) == 0:
        raise ValueError("umaban and win_umaban cannot be empty.")
    if len(umaban) != len(win_umaban):
        raise ValueError("umaban and win_umaban must have the same length.")
    else:
        # 順番が関係ある馬券種
        if bet_type in ["馬単", "三連単"]:
            return umaban == win_umaban
        # 順番が関係ない馬券種
        elif bet_type in ["単勝", "複勝", "馬連", "ワイド", "三連複"]:
            return set(umaban) == set(win_umaban)
        else:
            raise ValueError(f"Invalid bet_type: {bet_type}.")


class Evaluator:
    def __init__(
        self,
        return_tables_filepath: Path = PREPROCESSED_DIR / "return_tables.pickle",
        train_dir: Path = TRAIN_DIR,
        evaluation_filename: str = "evaluation.csv",
        output_dir: Path = OUTPUT_DIR,
        jra_odds_dir: Path = JRA_ODDS_DIR,
    ):
        self.return_tables = pd.read_pickle(return_tables_filepath)
        # 文字列型で読み込まれてしまうので、整数に変換
        self.return_tables["win_umaban"] = self.return_tables["win_umaban"].map(
            lambda x: [int(u) for u in x]
        )
        self.evaluation_df = pd.read_csv(train_dir / evaluation_filename, sep="\t")
        self.output_dir = output_dir
        self.jra_odds_dir = jra_odds_dir

    def _get_latest_odds(
        self,
        odds_source: str,
        bet_type: str,
        minutes_before: int,
    ) -> pd.DataFrame:
        """
        最新のオッズを取得する関数。

        Parameters
        ----------
        odds_source : str
            使用する直前オッズのソース。"jravan"または"scraping"のいずれか
        bet_type : str
            馬券種。"tanpuku", "umaren", "wide", "umatan", "sanrenpuku", "sanrentan"のいずれか
        minutes_before : int
            発走何分前のオッズを使用するか

        Returns
        -------
        pd.DataFrame
            最新のオッズを含むDataFrame
        """
        odds_table = pd.read_csv(
            ODDS_SOURCES[odds_source] / f"odds_{bet_type}.csv", sep="\t"
        )
        if odds_source == "jravan":
            # 発走時刻と発表時刻から指定分前のオッズを選択
            odds_table["minutes_before"] = (
                pd.to_datetime(odds_table["post_time"], format="%H:%M")
                - pd.to_datetime(odds_table["happyo_time"], format="%H:%M")
            ).dt.total_seconds() / 60
        elif odds_source == "scraping":
            # 例えば2分30秒前に取得するオッズは4分前オッズ扱いになる
            odds_table["minutes_before"] = (
                pd.to_datetime(odds_table["post_time"], format="%H:%M")
                - pd.to_datetime(
                    odds_table["created_at"].astype(str).str[8:], format="%H%M%S"
                )
            ).dt.total_seconds() // 60 + 2
        latest_odds = odds_table.query(f"minutes_before == {minutes_before}")
        if bet_type == "tanpuku":
            assert latest_odds.duplicated(subset=["race_id", "umaban"]).sum() == 0
        else:
            assert latest_odds.duplicated(subset=["race_id", "kumi"]).sum() == 0
        return latest_odds

    def _plot_results(self, result_df, save_filename):
        """
        結果をプロットする関数
        """
        fig, ax1 = plt.subplots()
        sns.lineplot(
            result_df, x="expect_return", y="return_rate", ax=ax1, label="return rate"
        )
        ax1.fill_between(
            result_df["expect_return"],
            y1=result_df["return_rate"] - result_df["std"],
            y2=result_df["return_rate"] + result_df["std"],
            alpha=0.3,
        )
        ax1.axhline(y=1.0, color="g", linestyle="--", alpha=0.7)
        ax1.legend(loc="upper left")
        ax2 = ax1.twinx()
        sns.lineplot(
            result_df,
            x="expect_return",
            y="sharp_ratio",
            ax=ax2,
            color="red",
            label="sharp ratio",
        )
        ax2.grid(False)
        ax2.legend(loc="upper right")
        fig.savefig(self.output_dir / save_filename)

    def calculate_payoff_per_race(
        self,
        bet_df: pd.DataFrame,
    ) -> pd.Series:
        """
        購入した馬券に基づいてレースごとの払戻金の合計を計算する関数。

        Parameters
        ----------
        bet_df : pd.DataFrame
            以下のカラムを持つ馬券購入情報のDataFrame:
            - race_id: レースID（例：202406020301）
            - bet_type: 馬券種 (例：'単勝')
            - umaban: 購入した馬番のリスト（例：[1, 2]）
            - amount: 購入金額（例：1000）

        Returns
        -------
        pd.Series
            race_idをインデックスとし、レースごとの払戻金を値とするSeries
        """
        # 空のDataFrameの場合は空のSeriesを返す
        if bet_df.empty:
            return pd.Series(dtype=float, name="payoff")

        merged_df = bet_df[["race_id", "bet_type", "umaban", "amount"]].merge(
            self.return_tables,
            on=["race_id", "bet_type"],
        )
        merged_df["is_hit"] = merged_df.apply(
            lambda x: is_hit(x["bet_type"], x["umaban"], x["win_umaban"]), axis=1
        )
        # 払い戻し額
        merged_df["payoff"] = (
            merged_df["return"] * merged_df["amount"] * merged_df["is_hit"] / 100
        )
        return merged_df.groupby("race_id")["payoff"].sum()

    def bet_by_expect_return(
        self,
        min_exp: int,
        max_exp: int,
        n_samples: int = 100,
        pred_col: str = "pred",
        odds_col: str = "tansho_odds",
        bet_type: str = "単勝",
        min_pred: float = 0.0,
        save_filename: str = "by_expect_return.png",
    ) -> pd.DataFrame:
        """
        期待値が閾値を超える馬券に賭ける戦略のシミュレーションを行い、
        回収率とシャープレシオをプロットする関数。

        Parameters
        ----------
        min_exp : int
            テストする最小期待値
        max_exp : int
            テストする最大期待値
        n_samples : int, optional
            期待値のテスト数, by default 100
        pred_col : str, optional
            予測確率のカラム名, by default "pred"
        odds_col : str, optional
            オッズのカラム名, by default "tansho_odds"
        bet_type : str, optional
            馬券種。"単勝"または"複勝"のみ指定可能, by default "単勝"
        min_pred : float, optional
            最小予測確率（この値未満の予測は賭けない）, by default 0.0
        save_filename : str, optional
            結果を保存するファイル名, by default "by_expect_return.png"

        Returns
        -------
        pd.DataFrame
            各期待値閾値における結果を含むDataFrame
            - expect_return: 期待値の閾値
            - total_bet: 総賭け数
            - total_payoff: 総払戻金額
            - return_rate: 回収率
            - std: 標準偏差
            - n_hits: 的中数
            - sharp_ratio: シャープレシオ
        """
        df = self.evaluation_df.copy()
        df["expect_return"] = df[odds_col] * df[pred_col]
        df["umaban"] = df["umaban"].apply(lambda x: [x])
        df["bet_type"] = bet_type
        df["amount"] = 1
        result = defaultdict(list)
        for exp in np.linspace(min_exp, max_exp, n_samples):
            bet_df = df.query(f"expect_return > {exp} & {pred_col} >= {min_pred}")
            total_bet = len(bet_df)
            if total_bet == 0:
                result["expect_return"].append(exp)
                result["total_bet"].append(0)
                result["total_payoff"].append(0)
                result["return_rate"].append(0)
                result["std"].append(0)
                result["n_hits"].append(0)
                continue
            payoff_per_race = self.calculate_payoff_per_race(bet_df)
            total_payoff = payoff_per_race.sum()
            return_rate = total_payoff / total_bet
            n_hits = (payoff_per_race > 0).sum()
            result["expect_return"].append(exp)
            result["total_bet"].append(total_bet)
            result["total_payoff"].append(total_payoff)
            result["return_rate"].append(return_rate)
            result["std"].append(
                np.sqrt(len(payoff_per_race)) * payoff_per_race.std() / len(bet_df)
            )
            result["n_hits"].append(n_hits)
        result_df = pd.DataFrame(result)
        result_df["sharp_ratio"] = (result_df["return_rate"] - 1) / result_df["std"]
        # 結果をプロット
        self._plot_results(result_df, save_filename)
        print("best result:")
        pprint(result_df.loc[result_df["sharp_ratio"].idxmax()].to_dict())
        return result_df

    def bet_by_expect_return_umaren(
        self,
        min_exp: float = 0.8,
        max_exp: float = 2.0,
        n_samples: int = 100,
        pred_col: str = "pred",
        odds_source: str = "jravan",
        minutes_before: int = 6,
        min_pred: float = 0.0,
        save_filename: str = "umaren_expect_return.png",
    ) -> pd.DataFrame:
        """
        馬連の期待値が閾値を超える馬券に賭ける戦略のシミュレーションを行い、
        回収率とシャープレシオをプロットする関数。

        各馬の勝率（1着になる確率）から馬連の確率を条件付き確率で計算し、
        その確率とオッズから期待値を算出。期待値が閾値を超える馬券のみに賭ける。

        Parameters
        ----------
        min_exp : float, optional
            テストする最小期待値, by default 0.8
        max_exp : float, optional
            テストする最大期待値, by default 2.0
        n_samples : int, optional
            期待値のテスト数, by default 100
        pred_col : str, optional
            予測確率のカラム名, by default "pred"
        odds_source : str, optional
            使用する直前オッズのソース。"jravan"または"scraping"のいずれか, by default "jravan"
        minutes_before : int, optional
            発走何分前のオッズを使用するか, by default 6
        save_filename : str, optional
            結果を保存するファイル名, by default "umaren_expect_return.png"

        Returns
        -------
        pd.DataFrame
            各期待値閾値における結果を含むDataFrame
            - expect_return: 期待値の閾値
            - total_bets: 総賭け数
            - total_payoff: 総払戻金額
            - return_rate: 回収率
            - std: 標準偏差
            - hits: 的中数
            - sharp_ratio: シャープレシオ
        """
        latest_odds = self._get_latest_odds(
            odds_source=odds_source, bet_type="umaren", minutes_before=minutes_before
        )
        # 確率が1の場合の除算エラーを回避
        # 予測確率に閾値を設ける（背景：https://note.com/dijzpeb/n/n9e8c2530bc47）
        eval_df = self.evaluation_df.query(f"{min_pred} <= {pred_col} < 1.0").copy()
        combinations_df = eval_df.merge(
            eval_df, on="race_id", suffixes=("_1", "_2")
        ).query("umaban_1 < umaban_2")
        # 条件付き確率の計算
        combinations_df["p1"] = combinations_df[f"{pred_col}_1"]
        combinations_df["p2"] = combinations_df[f"{pred_col}_2"]
        combinations_df["p_umaren"] = combinations_df["p1"] * (
            combinations_df["p2"] / (1 - combinations_df["p1"])
        ) + combinations_df["p2"] * (
            combinations_df["p1"] / (1 - combinations_df["p2"])
        )
        combinations_df["kumi"] = (
            combinations_df["umaban_1"].astype(str).str.zfill(2)
            + ","
            + combinations_df["umaban_2"].astype(str).str.zfill(2)
        )
        merged_df = pd.merge(
            combinations_df,
            latest_odds[["race_id", "kumi", "odds"]],
            on=["race_id", "kumi"],
            how="inner",
        )
        merged_df["expect_return"] = merged_df["p_umaren"] * merged_df["odds"]
        result = defaultdict(list)
        for exp in tqdm(np.linspace(min_exp, max_exp, n_samples)):
            bet_df = merged_df.query(f"expect_return > {exp}").copy()
            if bet_df.empty:
                result["expect_return"].append(exp)
                result["total_bets"].append(0)
                result["total_payoff"].append(0)
                result["return_rate"].append(0)
                result["std"].append(0)
                result["hits"].append(0)
                continue
            bet_df["bet_type"] = "馬連"
            bet_df["umaban"] = bet_df.apply(
                lambda row: [int(row["umaban_1"]), int(row["umaban_2"])], axis=1
            )
            bet_df["amount"] = 1
            payoff_per_race = self.calculate_payoff_per_race(bet_df)
            total_bet = len(bet_df)
            total_payoff = payoff_per_race.sum()
            hits = (payoff_per_race > 0).sum()
            result["expect_return"].append(exp)
            result["total_bets"].append(len(bet_df))
            result["total_payoff"].append(total_payoff)
            result["return_rate"].append(total_payoff / total_bet)
            result["std"].append(
                np.sqrt(len(payoff_per_race)) * payoff_per_race.std() / total_bet
            )
            result["hits"].append(hits)
        result_df = pd.DataFrame(result)
        result_df["sharp_ratio"] = (result_df["return_rate"] - 1) / result_df[
            "std"
        ].replace(0, np.nan)
        self._plot_results(result_df, save_filename)
        if len(result_df) > 0 and not result_df["sharp_ratio"].isna().all():
            best_idx = result_df["sharp_ratio"].fillna(-float("inf")).idxmax()
            print("Best result:")
            pprint(result_df.loc[best_idx].to_dict())
        return result_df

    def plot_calibration(
        self, pred_col="pred", target_col="target", n_bins=20, strategy="quantile"
    ):
        plot_calibration(self.evaluation_df, pred_col, target_col, n_bins, strategy)

    def box_top_n(
        self,
        sort_col: str = "pred",
        ascending: bool = False,
        n: int = 3,
        exp_name: str = "model",
    ):
        """
        sort_colで指定した列でソートし、上位n件のBOX馬券の的中率・回収率を
        シミュレーションする関数。
        """
        bet_df = (
            self.evaluation_df.sort_values(sort_col, ascending=ascending)
            .groupby("race_id")
            .head(n)
            .groupby("race_id")["umaban"]
            .apply(lambda x: list(x))
            .reset_index()
        )
        df = bet_df.merge(self.return_tables, on="race_id")
        # 的中判定。BOXで全通り賭けるシミュレーションなので、集合の包含関係で判定できる。
        df["hit"] = df.apply(
            lambda x: set(x["win_umaban"]).issubset(set(x["umaban"])), axis=1
        )
        # 馬券種ごとの的中率
        agg_hitrate = (
            df.groupby(["race_id", "bet_type"])["hit"]
            .max()
            .groupby("bet_type")
            .mean()
            .rename(f"hitrate_{exp_name}")
            .to_frame()
        )
        # 馬券種ごとの回収率
        df["hit_return"] = df["return"] * df["hit"]
        n_bets_dict = {
            "単勝": n,
            "複勝": n,
            "馬連": math.comb(n, 2),
            "ワイド": math.comb(n, 2),
            "馬単": math.perm(n, 2),
            "三連複": math.comb(n, 3),
            "三連単": math.perm(n, 3),
        }
        agg_df = df.groupby(["race_id", "bet_type"])["hit_return"].sum().reset_index()
        agg_df["n_bets"] = agg_df["bet_type"].map(n_bets_dict)
        agg_df = (
            agg_df.query("n_bets > 0")
            .groupby("bet_type")[["hit_return", "n_bets"]]
            .sum()
        )
        agg_returnrate = (
            (agg_df["hit_return"] / agg_df["n_bets"] / 100)
            .rename(f"returnrate_{exp_name}")
            .to_frame()
            .reset_index()
        )
        output_df = pd.merge(agg_hitrate, agg_returnrate, on="bet_type")
        output_df.insert(0, "topn", n)
        return output_df

    def summarize_box_top_n(
        self,
        sort_col: str = "pred",
        ascending: bool = False,
        n: int = 3,
        exp_name: str = "model",
        save_filename: str = "box_summary.csv",
    ) -> pd.DataFrame:
        """
        topnの的中率・回収率を人気順モデルと比較してまとめる関数。
        """
        summary_df = pd.merge(
            self.box_top_n("popularity", True, n, "pop"),  # 人気順モデル
            self.box_top_n(sort_col, ascending, n, exp_name),  # 実験モデル
            on=["topn", "bet_type"],
        )
        summary_df.to_csv(self.output_dir / save_filename, sep="\t")
        return summary_df

    def summarize_box_exp(
        self, sort_col: str = "pred", exp_name: str = "model"
    ) -> pd.DataFrame:
        """
        top1~3の的中率・回収率をまとめる関数。実験モデルの比較に使用。
        """
        summary_df = pd.concat(
            [
                self.box_top_n(n=1, exp_name=exp_name, sort_col=sort_col),
                self.box_top_n(n=2, exp_name=exp_name, sort_col=sort_col),
                self.box_top_n(n=3, exp_name=exp_name, sort_col=sort_col),
            ]
        )
        return summary_df

    def bet_by_expect_return_umatan(
        self,
        min_exp: float = 0.8,
        max_exp: float = 2.0,
        n_samples: int = 100,
        minutes_before: int = 4,
        min_pred: float = 0.0,
        pred_col: str = "pred",
        save_filename: str = "umatan_expect_return.png",
    ) -> pd.DataFrame:
        """
        馬単の期待値が閾値を超える馬券に賭ける戦略のシミュレーションを行い、
        回収率とシャープレシオをプロットする関数。
        """
        # 候補作成（馬単は scraping から取得）
        latest_odds = self._get_latest_odds("scraping", "umatan", minutes_before)
        eval_df = self.evaluation_df.query(f"{min_pred} <= {pred_col} < 1.0")[
            ["race_id", "umaban", pred_col]
        ].copy()
        combinations_df = eval_df.merge(
            eval_df, on="race_id", suffixes=("_1", "_2")
        ).query("umaban_1 != umaban_2")
        combinations_df["p1"] = combinations_df[f"{pred_col}_1"]
        combinations_df["p2"] = combinations_df[f"{pred_col}_2"]
        combinations_df["p_umatan"] = combinations_df["p1"] * (
            combinations_df["p2"] / (1 - combinations_df["p1"])
        )
        combinations_df["kumi"] = (
            combinations_df["umaban_1"].astype(str).str.zfill(2)
            + ","
            + combinations_df["umaban_2"].astype(str).str.zfill(2)
        )
        candidates = pd.merge(
            combinations_df,
            latest_odds[["race_id", "kumi", "odds"]],
            on=["race_id", "kumi"],
            how="inner",
        )
        candidates["expect_return"] = candidates["p_umatan"] * candidates["odds"]
        candidates["bet_type"] = "馬単"
        candidates["umaban"] = candidates.apply(
            lambda row: [int(row["umaban_1"]), int(row["umaban_2"])], axis=1
        )
        candidates["amount"] = 1

        # シミュレーション
        result = defaultdict(list)
        for exp in tqdm(np.linspace(min_exp, max_exp, n_samples)):
            bet_df = candidates.query(f"expect_return > {exp}").copy()
            # レース毎の点数制限は設けない
            if bet_df.empty:
                result["expect_return"].append(exp)
                result["total_bets"].append(0)
                result["total_payoff"].append(0)
                result["return_rate"].append(0)
                result["std"].append(0)
                result["hits"].append(0)
                continue
            payoff_per_race = self.calculate_payoff_per_race(bet_df)
            total_bet = len(bet_df)
            total_payoff = payoff_per_race.sum()
            hits = (payoff_per_race > 0).sum()
            result["expect_return"].append(exp)
            result["total_bets"].append(total_bet)
            result["total_payoff"].append(total_payoff)
            result["return_rate"].append(total_payoff / total_bet)
            result["std"].append(
                np.sqrt(len(payoff_per_race)) * payoff_per_race.std() / total_bet
            )
            result["hits"].append(hits)
        result_df = pd.DataFrame(result)
        result_df["sharp_ratio"] = (result_df["return_rate"] - 1) / result_df[
            "std"
        ].replace(0, np.nan)
        self._plot_results(result_df, save_filename)
        if len(result_df) > 0 and not result_df["sharp_ratio"].isna().all():
            best_idx = result_df["sharp_ratio"].fillna(-float("inf")).idxmax()
            print("Best result:")
            pprint(result_df.loc[best_idx].to_dict())
        return result_df

    def bet_by_expect_return_wide(
        self,
        min_exp: float = 0.8,
        max_exp: float = 2.0,
        n_samples: int = 100,
        minutes_before: int = 4,
        min_pred: float = 0.01,
        pred_col: str = "pred",
        save_filename: str = "wide_expect_return.png",
    ) -> pd.DataFrame:
        """
        ワイドの期待値が閾値を超える馬券に賭ける戦略のシミュレーションを行い、
        回収率とシャープレシオをプロットする関数。
        """
        # ワイドは scraping から取得
        latest_odds = self._get_latest_odds("scraping", "wide", minutes_before)
        eval_df = self.evaluation_df.query(f"{min_pred} <= {pred_col} < 1.0")[
            ["race_id", "umaban", pred_col]
        ].copy()
        combinations_df = eval_df.merge(
            eval_df, on="race_id", suffixes=("_1", "_2")
        ).query("umaban_1 < umaban_2")
        combinations_df["p1"] = combinations_df[f"{pred_col}_1"]
        combinations_df["p2"] = combinations_df[f"{pred_col}_2"]
        combinations_df["p_wide"] = combinations_df["p1"] * combinations_df["p2"]
        combinations_df["kumi"] = (
            combinations_df["umaban_1"].astype(str).str.zfill(2)
            + ","
            + combinations_df["umaban_2"].astype(str).str.zfill(2)
        )
        merged_df = pd.merge(
            combinations_df,
            latest_odds[["race_id", "kumi", "odds_low"]],
            on=["race_id", "kumi"],
            how="inner",
        )
        merged_df["expect_return"] = merged_df["p_wide"] * merged_df["odds_low"]
        merged_df["bet_type"] = "ワイド"
        merged_df["umaban"] = merged_df.apply(
            lambda row: [int(row["umaban_1"]), int(row["umaban_2"])], axis=1
        )
        merged_df["amount"] = 1

        result = defaultdict(list)
        for exp in tqdm(np.linspace(min_exp, max_exp, n_samples)):
            bet_df = merged_df.query(f"expect_return > {exp}").copy()
            # レース毎の点数制限は設けない
            if bet_df.empty:
                result["expect_return"].append(exp)
                result["total_bets"].append(0)
                result["total_payoff"].append(0)
                result["return_rate"].append(0)
                result["std"].append(0)
                result["hits"].append(0)
                continue
            payoff_per_race = self.calculate_payoff_per_race(bet_df)
            total_bet = len(bet_df)
            total_payoff = payoff_per_race.sum()
            hits = (payoff_per_race > 0).sum()
            result["expect_return"].append(exp)
            result["total_bets"].append(total_bet)
            result["total_payoff"].append(total_payoff)
            result["return_rate"].append(total_payoff / total_bet)
            result["std"].append(
                np.sqrt(len(payoff_per_race)) * payoff_per_race.std() / total_bet
            )
            result["hits"].append(hits)
        result_df = pd.DataFrame(result)
        result_df["sharp_ratio"] = (result_df["return_rate"] - 1) / result_df[
            "std"
        ].replace(0, np.nan)
        self._plot_results(result_df, save_filename)
        if len(result_df) > 0 and not result_df["sharp_ratio"].isna().all():
            best_idx = result_df["sharp_ratio"].fillna(-float("inf")).idxmax()
            print("Best result:")
            pprint(result_df.loc[best_idx].to_dict())
        return result_df

    def bet_by_expect_return_sanrenpuku(
        self,
        min_exp: float = 0.8,
        max_exp: float = 2.0,
        n_samples: int = 100,
        minutes_before: int = 4,
        min_pred: float = 0.0,
        pred_col: str = "pred",
        save_filename: str = "sanrenpuku_expect_return.png",
    ) -> pd.DataFrame:
        """
        三連複の期待値が閾値を超える馬券に賭ける戦略のシミュレーションを行い、
        回収率とシャープレシオをプロットする関数。
        """
        # 三連複は scraping 固定
        latest_odds = self._get_latest_odds("scraping", "sanrenpuku", minutes_before)
        eval_df = self.evaluation_df.query(f"{min_pred} <= {pred_col} < 1.0")[
            ["race_id", "umaban", pred_col]
        ].copy()
        combinations_1_2 = eval_df.merge(
            eval_df, on="race_id", suffixes=("_1", "_2")
        ).query("umaban_1 < umaban_2")
        combinations_df = (
            combinations_1_2.merge(eval_df, on="race_id")
            .rename(columns={"umaban": "umaban_3"})
            .query("umaban_2 < umaban_3")
        )
        # 条件付き確率の計算（全順列の合計）
        p1 = combinations_df[f"{pred_col}_1"]
        p2 = combinations_df[f"{pred_col}_2"]
        p3 = combinations_df[pred_col]
        p_1_2_3 = p1 * (p2 / (1 - p1)) * (p3 / (1 - p1 - p2))
        p_1_3_2 = p1 * (p3 / (1 - p1)) * (p2 / (1 - p1 - p3))
        p_2_1_3 = p2 * (p1 / (1 - p2)) * (p3 / (1 - p2 - p1))
        p_2_3_1 = p2 * (p3 / (1 - p2)) * (p1 / (1 - p2 - p3))
        p_3_1_2 = p3 * (p1 / (1 - p3)) * (p2 / (1 - p3 - p1))
        p_3_2_1 = p3 * (p2 / (1 - p3)) * (p1 / (1 - p3 - p2))
        combinations_df["p_sanrenpuku"] = (
            p_1_2_3 + p_1_3_2 + p_2_1_3 + p_2_3_1 + p_3_1_2 + p_3_2_1
        )
        combinations_df["kumi"] = (
            combinations_df["umaban_1"].astype(str).str.zfill(2)
            + ","
            + combinations_df["umaban_2"].astype(str).str.zfill(2)
            + ","
            + combinations_df["umaban_3"].astype(str).str.zfill(2)
        )
        merged_df = pd.merge(
            combinations_df,
            latest_odds[["race_id", "kumi", "odds"]],
            on=["race_id", "kumi"],
            how="inner",
        )
        merged_df["expect_return"] = merged_df["p_sanrenpuku"] * merged_df["odds"]
        merged_df["bet_type"] = "三連複"
        merged_df["umaban"] = merged_df.apply(
            lambda row: [
                int(row["umaban_1"]),
                int(row["umaban_2"]),
                int(row["umaban_3"]),
            ],
            axis=1,
        )
        merged_df["amount"] = 1

        result = defaultdict(list)
        for exp in tqdm(np.linspace(min_exp, max_exp, n_samples)):
            bet_df = merged_df.query(f"expect_return > {exp}").copy()
            # レース毎の点数制限は設けない
            if bet_df.empty:
                result["expect_return"].append(exp)
                result["total_bets"].append(0)
                result["total_payoff"].append(0)
                result["return_rate"].append(0)
                result["std"].append(0)
                result["hits"].append(0)
                continue
            payoff_per_race = self.calculate_payoff_per_race(bet_df)
            total_bet = len(bet_df)
            total_payoff = payoff_per_race.sum()
            hits = (payoff_per_race > 0).sum()
            result["expect_return"].append(exp)
            result["total_bets"].append(total_bet)
            result["total_payoff"].append(total_payoff)
            result["return_rate"].append(total_payoff / total_bet)
            result["std"].append(
                np.sqrt(len(payoff_per_race)) * payoff_per_race.std() / total_bet
            )
            result["hits"].append(hits)
        result_df = pd.DataFrame(result)
        result_df["sharp_ratio"] = (result_df["return_rate"] - 1) / result_df[
            "std"
        ].replace(0, np.nan)
        self._plot_results(result_df, save_filename)
        if len(result_df) > 0 and not result_df["sharp_ratio"].isna().all():
            best_idx = result_df["sharp_ratio"].fillna(-float("inf")).idxmax()
            print("Best result:")
            pprint(result_df.loc[best_idx].to_dict())
        return result_df

    def bet_by_expect_return_sanrentan(
        self,
        min_exp: float = 0.8,
        max_exp: float = 2.0,
        n_samples: int = 100,
        minutes_before: int = 4,
        min_pred: float = 0.0,
        pred_col: str = "pred",
        save_filename: str = "sanrentan_expect_return.png",
    ) -> pd.DataFrame:
        """
        三連単の期待値が閾値を超える馬券に賭ける戦略のシミュレーションを行い、
        回収率とシャープレシオをプロットする関数。
        """
        # 三連単は scraping 固定
        latest_odds = self._get_latest_odds("scraping", "sanrentan", minutes_before)
        eval_df = self.evaluation_df.query(f"{min_pred} <= {pred_col} < 1.0")[
            ["race_id", "umaban", pred_col]
        ].copy()
        combinations_1_2 = eval_df.merge(
            eval_df, on="race_id", suffixes=("_1", "_2")
        ).query("umaban_1 != umaban_2")
        combinations_df = (
            combinations_1_2.merge(eval_df, on="race_id")
            .rename(columns={"umaban": "umaban_3"})
            .query("umaban_2 != umaban_3 and umaban_1 != umaban_3")
        )
        # P(A,B,C) = P(A) * P(B|A) * P(C|A,B)
        p1 = combinations_df[f"{pred_col}_1"]
        p2 = combinations_df[f"{pred_col}_2"]
        p3 = combinations_df[pred_col]
        combinations_df["p_sanrentan"] = p1 * (p2 / (1 - p1)) * (p3 / (1 - p1 - p2))
        combinations_df["kumi"] = (
            combinations_df["umaban_1"].astype(str).str.zfill(2)
            + ","
            + combinations_df["umaban_2"].astype(str).str.zfill(2)
            + ","
            + combinations_df["umaban_3"].astype(str).str.zfill(2)
        )
        merged_df = pd.merge(
            combinations_df,
            latest_odds[["race_id", "kumi", "odds"]],
            on=["race_id", "kumi"],
            how="inner",
        )
        merged_df["expect_return"] = merged_df["p_sanrentan"] * merged_df["odds"]
        merged_df["bet_type"] = "三連単"
        merged_df["umaban"] = merged_df.apply(
            lambda row: [
                int(row["umaban_1"]),
                int(row["umaban_2"]),
                int(row["umaban_3"]),
            ],
            axis=1,
        )
        merged_df["amount"] = 1

        result = defaultdict(list)
        for exp in tqdm(np.linspace(min_exp, max_exp, n_samples)):
            bet_df = merged_df.query(f"expect_return > {exp}").copy()
            if bet_df.empty:
                result["expect_return"].append(exp)
                result["total_bets"].append(0)
                result["total_payoff"].append(0)
                result["return_rate"].append(0)
                result["std"].append(0)
                result["hits"].append(0)
                continue
            payoff_per_race = self.calculate_payoff_per_race(bet_df)
            total_bet = len(bet_df)
            total_payoff = payoff_per_race.sum()
            hits = (payoff_per_race > 0).sum()
            result["expect_return"].append(exp)
            result["total_bets"].append(total_bet)
            result["total_payoff"].append(total_payoff)
            result["return_rate"].append(total_payoff / total_bet)
            result["std"].append(
                np.sqrt(len(payoff_per_race)) * payoff_per_race.std() / total_bet
            )
            result["hits"].append(hits)
        result_df = pd.DataFrame(result)
        result_df["sharp_ratio"] = (result_df["return_rate"] - 1) / result_df[
            "std"
        ].replace(0, np.nan)
        self._plot_results(result_df, save_filename)
        if len(result_df) > 0 and not result_df["sharp_ratio"].isna().all():
            best_idx = result_df["sharp_ratio"].fillna(-float("inf")).idxmax()
            print("Best result:")
            pprint(result_df.loc[best_idx].to_dict())
        return result_df
