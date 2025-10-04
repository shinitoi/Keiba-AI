import pickle
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

DATA_DIR = Path("..", "data")
INPUT_DIR = DATA_DIR / "02_features"
OUTPUT_DIR = DATA_DIR / "03_train"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# オッズソースのパスを定義
JRA_ODDS_DIR = Path("..", "..", "jra_odds")
ODDS_SOURCES = {
    "jravan": JRA_ODDS_DIR / "by_jravan" / "data" / "table",
    "scraping": JRA_ODDS_DIR / "by_scraping" / "data" / "table",
    "fixed": None,  # 直前オッズを使わない場合
}


class Dataset:
    def __init__(
        self,
        train_start_date: str,
        valid_start_date: str,
        test_start_date: str | None = None,
        test_end_date: str | None = None,
        input_dir: Path = INPUT_DIR,
        odds_source: str = "jravan",
        minutes_before: int = 6,
        odds_table_filename: str = "odds_tanpuku.csv",
        features_filename: str = "features.csv",
        rank_threshold: int = 1,
        target_strategy: int = 1,
    ) -> None:
        """
        学習用のデータセットを作成するクラス

        Parameters
        ----------
        train_start_date : str
            学習データの開始日（YYYY-MM-DD形式）
        valid_start_date : str
            検証データの開始日（YYYY-MM-DD形式）
        test_start_date : str | None, default=None
            テストデータの開始日（YYYY-MM-DD形式）。オフライン検証時のみ使用
        test_end_date : str | None, default=None
            テストデータの終了日（YYYY-MM-DD形式）。オフライン検証時のみ使用
        input_dir : Path, default=INPUT_DIR
            特徴量ファイルが格納されているディレクトリパス
        odds_source : str, default="jravan"
            使用する直前オッズのソース。"jravan"、"scraping"、"fixed"（確定オッズ）のいずれか。
            直前オッズを取得できていない場合、"fixed"を指定する。
        minutes_before : int, default=6
            発走何分前のオッズを使用するか（テストデータのオッズ置換時に使用）
        odds_table_filename : str, default="odds_tanpuku.csv"
            オッズテーブルファイルの名前
        features_filename : str, default="features.csv"
            特徴量ファイルの名前
        rank_threshold : int, default=1
            着順の閾値（この順位以内を正例とする）。単勝モデルであれば1、複勝モデルであれば3を指定
        target_strategy : int, default=1
            目的変数（`target_mod`列）の作成方法を指定
            0: rank==1のみを1、それ以外を0とする
            1: rank==1またはtime_rank==1かつ着差がハナの場合を1、それ以外を0とする
            2: time_rank==1のみを1、それ以外を0とする
            （詳しくは#22の記事: https://note.com/dijzpeb/n/nef0d54028813 を参照）

        Notes
        -----
        - データは指定された期間で学習・検証・テストに分割され、クラス属性の train_df, valid_df, test_df に格納される
        - test_start_date と test_end_date が None の場合、テストデータは作成されない
        - odds_source が "fixed" でない場合、テストデータのオッズを直前オッズに置き換える
        """
        self.odds_source = odds_source
        features = pd.read_csv(input_dir / features_filename, sep="\t")

        # 目的変数の作成
        features = self._create_target_variable(
            features, rank_threshold, target_strategy
        )

        # 学習データとテストデータに分割
        self._split_data(
            features,
            train_start_date,
            valid_start_date,
            test_start_date,
            test_end_date,
        )

        # テストデータの単勝オッズを直前オッズに置き換え
        if self.test_df is not None and self.odds_source != "fixed":
            self._replace_test_odds(
                odds_table_dir=ODDS_SOURCES[self.odds_source],
                odds_table_filename=odds_table_filename,
                minutes_before=minutes_before,
            )

    def _create_target_variable(
        self,
        features: pd.DataFrame,
        rank_threshold: int,
        target_strategy: int,
    ) -> pd.DataFrame:
        features["target"] = (features["rank"] <= rank_threshold).astype(int)
        if target_strategy == 0:
            features["target_mod"] = (features["rank"] <= rank_threshold).astype(int)
        elif target_strategy == 1:
            features["target_mod"] = (
                (features["rank"] <= rank_threshold)
                | (features["time_rank"] <= rank_threshold)
                & (features["着差"] == "ハナ")
            ).astype(int)
        elif target_strategy == 2:
            features["target_mod"] = (features["time_rank"] <= rank_threshold).astype(
                int
            )
        else:
            raise ValueError("target_strategyは0, 1, 2のいずれかを指定してください。")
        return features

    def _split_data(
        self,
        features: pd.DataFrame,
        train_start_date: str,
        valid_start_date: str,
        test_start_date: str | None,
        test_end_date: str | None,
    ) -> None:
        if test_start_date is None or test_end_date is None:
            self.train_df = features.query(
                f"date >= '{train_start_date}' and date < '{valid_start_date}'"
            )
            self.valid_df = features.query(f"date >= '{valid_start_date}'")
            self.test_df = None
        else:
            self.train_df = features.query(
                f"date >= '{train_start_date}' and date < '{valid_start_date}'"
            )
            self.valid_df = features.query(
                f"date >= '{valid_start_date}' and date < '{test_start_date}'"
            )
            self.test_df = features.query(
                f"date >= '{test_start_date}' and date <= '{test_end_date}'"
            )

    def _replace_test_odds(
        self,
        odds_table_dir: Path,
        odds_table_filename: str,
        minutes_before: int,
    ) -> None:
        """
        テストデータの単勝オッズを直前オッズに置き換える
        """
        odds_table = pd.read_csv(odds_table_dir / odds_table_filename, sep="\t")
        if self.odds_source == "jravan":
            # 発走時刻と発表時刻からレース直前のオッズを選択
            odds_table["minutes_before"] = (
                pd.to_datetime(odds_table["post_time"], format="%H:%M")
                - pd.to_datetime(odds_table["happyo_time"], format="%H:%M")
            ).dt.total_seconds() / 60
        elif self.odds_source == "scraping":
            # 必ずしも正確な発表時刻を狙えないため、取得日時ベースで計算する
            # 例えば2分30秒前に取得するオッズは4分前オッズ扱いになる
            odds_table["minutes_before"] = (
                pd.to_datetime(odds_table["post_time"], format="%H:%M")
                - pd.to_datetime(
                    odds_table["created_at"].astype(str).str[8:], format="%H%M%S"
                )
            ).dt.total_seconds() // 60 + 2
        latest_odds = odds_table.query(f"minutes_before == {minutes_before}")[
            ["race_id", "umaban", "tan_odds", "fuku_odds_low", "fuku_odds_high"]
        ]
        # テストデータにマージして単勝オッズ・人気を置き換え
        self.test_df = self.test_df.merge(
            latest_odds,
            on=["race_id", "umaban"],
        ).rename(
            columns={
                "tansho_odds": "tansho_odds_fixed",
                "popularity": "popularity_fixed",
                "tan_odds": "tansho_odds",
            }
        )
        self.test_df["popularity"] = self.test_df.groupby("race_id")[
            "tansho_odds"
        ].rank(ascending=True, method="min")


class Trainer:
    def __init__(
        self,
        config_filepath: Path = "config.yaml",
        output_dir: Path = OUTPUT_DIR,
    ):
        with open(config_filepath, "r") as f:
            config = yaml.safe_load(f)
            self.feature_cols = config["features"]
            self.params = config["params"]
        self.output_dir = output_dir

    def run(
        self,
        dataset: Dataset,
        importance_filename: str = "importance",
        model_filename: str = "model.pkl",
        calibration_model_filename: str = "calibration_model.pkl",
        evaluation_filename: str = "evaluation.csv",
        skip_train: bool = False,
    ) -> pd.DataFrame | None:
        """
        モデルの学習、評価、および結果の保存を実行するメソッド

        Parameters
        ----------
        dataset : Dataset
            学習・検証・テスト用のデータセット
        importance_filename : str, default="importance"
            特徴量重要度を保存するファイル名（拡張子なし）
        model_filename : str, default="model.pkl"
            学習したモデルを保存するファイル名
        calibration_model_filename : str, default="calibration_model.pkl"
            キャリブレーションモデルを保存するファイル名
        evaluation_filename : str, default="evaluation.csv"
            テストデータの評価結果を保存するファイル名
        skip_train : bool, default=False
            学習をスキップするかどうか。True の場合は output_dir から学習済みモデルと
            キャリブレーションモデルを読み込み、testdataに対する予測のみを計算する。

        Returns
        -------
        pd.DataFrame | None
            - オフライン検証時：テストデータに対する予測結果を格納したDataFrame
            - 本番運用時：None

        Notes
        -----
        - 学習済みモデル、キャリブレーションモデル、特徴量重要度、評価結果がoutput_dirに保存される
        - テストデータがある場合はlog lossが計算され、コンソールに表示される
        """
        if skip_train:
            # 既存モデルとキャリブレーションモデルを読み込み
            with open(self.output_dir / model_filename, "rb") as f:
                model = pickle.load(f)
            with open(self.output_dir / calibration_model_filename, "rb") as f:
                ir = pickle.load(f)
        else:
            # データセットの作成
            lgb_train = lgb.Dataset(
                dataset.train_df[self.feature_cols], dataset.train_df["target_mod"]
            )
            lgb_valid = lgb.Dataset(
                dataset.valid_df[self.feature_cols],
                dataset.valid_df["target_mod"],
                reference=lgb_train,
            )
            # 学習の実行
            model = lgb.train(
                params=self.params,
                train_set=lgb_train,
                num_boost_round=10000,
                valid_sets=[lgb_valid],
                callbacks=[
                    lgb.log_evaluation(100),
                    lgb.early_stopping(stopping_rounds=100),
                ],
            )
            with open(self.output_dir / model_filename, "wb") as f:
                pickle.dump(model, f)
            # 特徴量重要度の可視化
            lgb.plot_importance(
                model, importance_type="gain", figsize=(30, 15), max_num_features=50
            )
            plt.savefig(self.output_dir / f"{importance_filename}.png")
            plt.close()
            importance_df = pd.DataFrame(
                {
                    "feature": model.feature_name(),
                    "importance": model.feature_importance(importance_type="gain"),
                }
            ).sort_values("importance", ascending=False)
            importance_df.to_csv(
                self.output_dir / f"{importance_filename}.csv",
                index=False,
                sep="\t",
            )
            # キャリブレーション補正
            ir = IsotonicRegression(out_of_bounds="clip")
            df_ir_train = dataset.valid_df.copy()
            df_ir_train["pred"] = model.predict(
                df_ir_train[self.feature_cols], num_iteration=model.best_iteration
            )
            ir.fit(df_ir_train["pred"], df_ir_train["target"])
            with open(self.output_dir / calibration_model_filename, "wb") as f:
                pickle.dump(ir, f)
        if dataset.test_df is not None:
            # テストデータに対してスコアリング
            if dataset.odds_source == "fixed":
                evaluation_df = dataset.test_df[
                    [
                        "race_id",
                        "horse_id",
                        "target",
                        "target_mod",
                        "rank",
                        "tansho_odds",
                        "popularity",
                        "umaban",
                    ]
                ].copy()
            else:
                evaluation_df = dataset.test_df[
                    [
                        "race_id",
                        "horse_id",
                        "target",
                        "target_mod",
                        "rank",
                        "tansho_odds",
                        "tansho_odds_fixed",
                        "fuku_odds_low",
                        "fuku_odds_high",
                        "popularity",
                        "umaban",
                    ]
                ].copy()
            evaluation_df["pred"] = model.predict(
                dataset.test_df[self.feature_cols], num_iteration=model.best_iteration
            )
            evaluation_df["pred_calibrated"] = ir.predict(evaluation_df["pred"])
            logloss_target_mod_vs_pred = log_loss(
                evaluation_df["target_mod"], evaluation_df["pred"]
            )
            logloss_target_vs_pred = log_loss(
                evaluation_df["target"], evaluation_df["pred"]
            )
            logloss_target_vs_pred_calibrated = log_loss(
                evaluation_df["target"], evaluation_df["pred_calibrated"]
            )
            print("-" * 20 + " result " + "-" * 20)
            print(
                f"test_df binary_logloss (target_mod vs pred): {logloss_target_mod_vs_pred}"
            )
            print(f"test_df binary_logloss (target vs pred): {logloss_target_vs_pred}")
            print(
                f"test_df binary_logloss (target vs pred_calibrated): {logloss_target_vs_pred_calibrated}"
            )
            evaluation_df.to_csv(
                self.output_dir / evaluation_filename, sep="\t", index=False
            )
            return evaluation_df
