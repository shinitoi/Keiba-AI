import pickle
from pathlib import Path

import pandas as pd
import yaml
from extract_odds import RealtimeOdds

DATA_DIR = Path("..", "data")
MODEL_DIR = DATA_DIR / "03_train"


class Predictor:
    def __init__(
        self,
        race_id: str,
        realtime_odds: RealtimeOdds,
        model_dir: Path = MODEL_DIR,
        model_filename: Path = "model_latest.pkl",
        config_filepath: Path = "config.yaml",
    ):
        """
        予測モデルを利用して馬券候補を作成するクラスの初期化

        Parameters
        ----------
        race_id : str
            対象レースID（例：202505020301）
        realtime_odds : RealtimeOdds
            直前オッズ取得済みのRealtimeOddsインスタンス
        model_dir : Path, optional
            モデルファイルが格納されているディレクトリ, by default MODEL_DIR
        model_filename : Path, optional
            モデルファイル名, by default "model_latest.pkl"
        config_filepath : Path, optional
            学習時の設定ファイルのパス, by default "config.yaml"
        """
        self.race_id = race_id
        self.realtime_odds = realtime_odds
        with open(config_filepath, "r") as f:
            self.feature_cols = yaml.safe_load(f)["features"]
        with open(model_dir / model_filename, "rb") as f:
            self.model = pickle.load(f)

    def create_prediction_df(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        特徴量データを元に予測結果のデータフレームを作成する

        Parameters
        ----------
        features : pd.DataFrame
            特徴量データフレーム

        Returns
        -------
        pd.DataFrame
            予測結果のデータフレーム（race_id, umaban, predを含む）
        """
        features["tansho_odds"] = features["umaban"].map(self.realtime_odds.tansho)
        features["popularity"] = features["tansho_odds"].rank(
            ascending=True, method="min"
        )
        prediction_df = features[["race_id", "umaban"]].copy()
        prediction_df["pred"] = self.model.predict(features[self.feature_cols])
        self.prediction_df = prediction_df
        return prediction_df

    def create_candidates_tansho(
        self,
        pred_col: str = "pred",
        min_pred: float = 0.0,
        bet_amount: int = 100,
    ) -> pd.DataFrame:
        """
        単勝の馬券候補を作成する

        Parameters
        ----------
        pred_col : str, optional
            予測勝率のカラム名, by default "pred"
        min_pred : float, optional
            予測勝率による足切り, by default 0.0
        bet_amount : int, optional
            購入金額, by default 100

        Returns
        -------
        pd.DataFrame
            単勝の馬券候補
        """
        df = self.prediction_df.query(f"{min_pred} <= {pred_col} < 1.0").copy()
        df["odds"] = df["umaban"].map(self.realtime_odds.tansho)
        df["umaban"] = df["umaban"].apply(lambda x: [x])
        df["bet_type"] = "単勝"
        df["amount"] = bet_amount
        df["expect_return"] = df[pred_col] * df["odds"]
        return df[["race_id", "bet_type", "umaban", "amount", "expect_return"]]

    def create_candidates_umaren(
        self,
        pred_col: str = "pred",
        min_pred: float = 0.0,
        bet_amount: int = 100,
    ) -> pd.DataFrame:
        """
        馬連の馬券候補を作成する

        Parameters
        ----------
        pred_col : str, optional
            予測勝率のカラム名, by default "pred"
        min_pred : float, optional
            予測勝率による足切り, by default 0.0
        bet_amount : int, optional
            購入金額, by default 100

        Returns
        -------
        pd.DataFrame
            馬連の馬券候補
        """
        prediction_df = self.prediction_df.query(
            f"{min_pred} <= {pred_col} < 1.0"
        ).copy()
        df = prediction_df.merge(
            prediction_df, on="race_id", suffixes=("_1", "_2")
        ).query("umaban_1 < umaban_2")
        # 条件付き確率の計算
        df["p1"] = df[f"{pred_col}_1"]
        df["p2"] = df[f"{pred_col}_2"]
        df["p_umaren"] = df["p1"] * (df["p2"] / (1 - df["p1"])) + df["p2"] * (
            df["p1"] / (1 - df["p2"])
        )
        df["kumi"] = (
            df["umaban_1"].astype(str).str.zfill(2)
            + ","
            + df["umaban_2"].astype(str).str.zfill(2)
        )
        df["odds"] = df["kumi"].map(self.realtime_odds.umaren)
        df.dropna(subset=["odds"], inplace=True)
        df["expect_return"] = df["p_umaren"] * df["odds"]
        df["bet_type"] = "馬連"
        df["umaban"] = df.apply(
            lambda row: [int(row["umaban_1"]), int(row["umaban_2"])], axis=1
        )
        df["amount"] = bet_amount
        return df[["race_id", "bet_type", "umaban", "amount", "expect_return"]]

    def create_candidates_umatan(
        self,
        pred_col: str = "pred",
        min_pred: float = 0.0,
        bet_amount: int = 100,
    ) -> pd.DataFrame:
        """
        馬単の馬券候補を作成する

        Parameters
        ----------
        pred_col : str, optional
            予測勝率のカラム名, by default "pred"
        min_pred : float, optional
            予測勝率による足切り, by default 0.0
        bet_amount : int, optional
            購入金額, by default 100

        Returns
        -------
        pd.DataFrame
            馬単の馬券候補
        """
        prediction_df = self.prediction_df.query(
            f"{min_pred} <= {pred_col} < 1.0"
        ).copy()
        # 全ての馬単の組み合わせを作成
        df = prediction_df.merge(
            prediction_df, on="race_id", suffixes=("_1", "_2")
        ).query("umaban_1 != umaban_2")
        # 条件付き確率の計算
        df["p1"] = df[f"{pred_col}_1"]
        df["p2"] = df[f"{pred_col}_2"]
        df["p_umatan"] = df["p1"] * df["p2"] / (1 - df["p1"])
        df["kumi"] = (
            df["umaban_1"].astype(str).str.zfill(2)
            + ","
            + df["umaban_2"].astype(str).str.zfill(2)
        )
        df["odds"] = df["kumi"].map(self.realtime_odds.umatan)
        df.dropna(subset=["odds"], inplace=True)
        df["expect_return"] = df["p_umatan"] * df["odds"]
        df["bet_type"] = "馬単"
        df["umaban"] = df.apply(
            lambda row: [int(row["umaban_1"]), int(row["umaban_2"])], axis=1
        )
        df["amount"] = bet_amount
        return df[["race_id", "bet_type", "umaban", "amount", "expect_return"]]

    def create_candidates_sanrenpuku(
        self,
        pred_col: str = "pred",
        min_pred: float = 0.0,
        bet_amount: int = 100,
    ) -> pd.DataFrame:
        """
        三連複の馬券候補を作成する

        Parameters
        ----------
        pred_col : str, optional
            予測勝率のカラム名, by default "pred"
        min_pred : float, optional
            予測勝率による足切り, by default 0.0
        bet_amount : int, optional
            購入金額, by default 100

        Returns
        -------
        pd.DataFrame
            三連複の馬券候補
        """
        prediction_df = self.prediction_df.query(
            f"{min_pred} <= {pred_col} < 1.0"
        ).copy()
        # 全ての三連複の組み合わせを作成
        combinations_1_2 = prediction_df.merge(
            prediction_df, on="race_id", suffixes=("_1", "_2")
        ).query("umaban_1 < umaban_2")
        df = (
            combinations_1_2.merge(prediction_df, on="race_id")
            .rename(columns={"umaban": "umaban_3", pred_col: f"{pred_col}_3"})
            .query("umaban_2 < umaban_3")
        )
        # 条件付き確率の計算
        df["p1"] = df[f"{pred_col}_1"]
        df["p2"] = df[f"{pred_col}_2"]
        df["p3"] = df[f"{pred_col}_3"]
        # 1着目が馬1, 2着目が馬2, 3着目が馬3 の確率
        p_1_2_3 = (
            df["p1"]
            * (df["p2"] / (1 - df["p1"]))
            * (df["p3"] / (1 - df["p1"] - df["p2"]))
        )
        # 1着目が馬1, 2着目が馬3, 3着目が馬2 の確率
        p_1_3_2 = (
            df["p1"]
            * (df["p3"] / (1 - df["p1"]))
            * (df["p2"] / (1 - df["p1"] - df["p3"]))
        )
        # 1着目が馬2, 2着目が馬1, 3着目が馬3 の確率
        p_2_1_3 = (
            df["p2"]
            * (df["p1"] / (1 - df["p2"]))
            * (df["p3"] / (1 - df["p2"] - df["p1"]))
        )
        # 1着目が馬2, 2着目が馬3, 3着目が馬1 の確率
        p_2_3_1 = (
            df["p2"]
            * (df["p3"] / (1 - df["p2"]))
            * (df["p1"] / (1 - df["p2"] - df["p3"]))
        )
        # 1着目が馬3, 2着目が馬1, 3着目が馬2 の確率
        p_3_1_2 = (
            df["p3"]
            * (df["p1"] / (1 - df["p3"]))
            * (df["p2"] / (1 - df["p3"] - df["p1"]))
        )
        # 1着目が馬3, 2着目が馬2, 3着目が馬1 の確率
        p_3_2_1 = (
            df["p3"]
            * (df["p2"] / (1 - df["p3"]))
            * (df["p1"] / (1 - df["p3"] - df["p2"]))
        )
        # 各組み合わせの確率を合計して三連複の確率を計算
        df["p_sanrenpuku"] = p_1_2_3 + p_1_3_2 + p_2_1_3 + p_2_3_1 + p_3_1_2 + p_3_2_1
        # オッズを結合
        df["kumi"] = (
            df["umaban_1"].astype(str).str.zfill(2)
            + ","
            + df["umaban_2"].astype(str).str.zfill(2)
            + ","
            + df["umaban_3"].astype(str).str.zfill(2)
        )
        df["odds"] = df["kumi"].map(self.realtime_odds.sanrenpuku)
        df.dropna(subset=["odds"], inplace=True)
        df["expect_return"] = df["p_sanrenpuku"] * df["odds"]
        df["bet_type"] = "三連複"
        df["umaban"] = df.apply(
            lambda row: [
                int(row["umaban_1"]),
                int(row["umaban_2"]),
                int(row["umaban_3"]),
            ],
            axis=1,
        )
        df["amount"] = bet_amount
        return df[["race_id", "bet_type", "umaban", "amount", "expect_return"]]

    def create_candidates_sanrentan(
        self,
        pred_col: str = "pred",
        min_pred: float = 0.0,
        bet_amount: int = 100,
    ) -> pd.DataFrame:
        """
        三連単の馬券候補を作成する

        Parameters
        ----------
        pred_col : str, optional
            予測勝率のカラム名, by default "pred"
        min_pred : float, optional
            予測勝率による足切り, by default 0.0
        bet_amount : int, optional
            購入金額, by default 100

        Returns
        -------
        pd.DataFrame
            三連単の馬券候補
        """
        prediction_df = self.prediction_df.query(
            f"{min_pred} <= {pred_col} < 1.0"
        ).copy()
        # 全ての三連単の組み合わせを作成
        combinations_1_2 = prediction_df.merge(
            prediction_df, on="race_id", suffixes=("_1", "_2")
        ).query("umaban_1 != umaban_2")
        df = (
            combinations_1_2.merge(prediction_df, on="race_id")
            .rename(columns={"umaban": "umaban_3", pred_col: f"{pred_col}_3"})
            .query("umaban_3 != umaban_1 and umaban_3 != umaban_2")
        )
        # 条件付き確率の計算
        df["p1"] = df[f"{pred_col}_1"]
        df["p2"] = df[f"{pred_col}_2"]
        df["p3"] = df[f"{pred_col}_3"]
        # 1着目が馬1, 2着目が馬2, 3着目が馬3 の確率
        df["p_sanrentan"] = (
            df["p1"]
            * (df["p2"] / (1 - df["p1"]))
            * (df["p3"] / (1 - df["p1"] - df["p2"]))
        )
        # オッズを結合
        df["kumi"] = (
            df["umaban_1"].astype(str).str.zfill(2)
            + ","
            + df["umaban_2"].astype(str).str.zfill(2)
            + ","
            + df["umaban_3"].astype(str).str.zfill(2)
        )
        df["odds"] = df["kumi"].map(self.realtime_odds.sanrentan)
        df.dropna(subset=["odds"], inplace=True)
        df["expect_return"] = df["p_sanrentan"] * df["odds"]
        df["bet_type"] = "三連単"
        df["umaban"] = df.apply(
            lambda row: [
                int(row["umaban_1"]),
                int(row["umaban_2"]),
                int(row["umaban_3"]),
            ],
            axis=1,
        )
        df["amount"] = bet_amount
        return df[["race_id", "bet_type", "umaban", "amount", "expect_return"]]
