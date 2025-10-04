import argparse
import asyncio
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import preprocessing
from apscheduler.schedulers.blocking import BlockingScheduler
from auto_vote import IPATVoter
from extract_odds import RealtimeOdds
from feature_engineering_prediction import PredictionFeatureCreator
from prediction import Predictor

PREDICTION_DIR = Path("..", "..", "common", "data", "prediction")
LOG_DIR = Path("..", "log")
LOG_DIR.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
log_filepath = LOG_DIR / f"execute_vote_{timestamp}.log"
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        # logging.StreamHandler(),  # コンソール出力が欲しい場合はコメントアウトを外す
        logging.FileHandler(log_filepath, encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)
logging.getLogger("apscheduler").setLevel(logging.WARNING)


def prepare_horse_tables():
    logger.info("当日出走馬テーブルの前処理を開始します")
    # 当日出走馬の過去成績テーブルの前処理
    horse_results_preprocessed = preprocessing.process_horse_results(
        population_dir=PREDICTION_DIR,
        population_filename="population.csv",
        input_filename="horse_results_prediction.csv",
        output_filename="horse_results_prediction.csv",
    )
    logger.info(
        "horse_results_preprocessed:\n"
        + horse_results_preprocessed.head().to_string(index=False)
    )
    # 当日出走馬の血統テーブルの前処理
    peds_preprocessed = preprocessing.process_peds(
        population_dir=PREDICTION_DIR,
        population_filename="population.csv",
        input_filename="peds_prediction.csv",
        output_filename="peds_prediction.csv",
    )
    logger.info(
        "peds_preprocessed:\n" + peds_preprocessed.head().to_string(index=False)
    )


def vote(
    race_id: str,
    ipat_voter: IPATVoter,
    dev_mode: bool = False,
    headless: bool = True,
):
    logger.info(f"{race_id}の処理を開始します")
    # 特徴量作成
    pfc = PredictionFeatureCreator(race_id=race_id)
    pfc.create_features()
    # 特徴量のnull rateとzero rateを確認
    null_rate = (pfc.features.isnull().sum() / len(pfc.features) * 100).round(2)
    zero_rate = ((pfc.features == 0).sum() / len(pfc.features) * 100).round(2)
    logger.debug("Null rate (%):")
    for col, rate in null_rate.items():
        logger.debug(f"  {col}: {rate}")
    logger.debug("Zero rate (%):")
    for col, rate in zero_rate.items():
        logger.debug(f"  {col}: {rate}")
    # オッズ取得
    realtime_odds = RealtimeOdds(race_id=race_id)
    asyncio.run(realtime_odds.scrape_html(headless=headless))
    realtime_odds.extract_tansho()
    realtime_odds.extract_umaren()
    # realtime_odds.extract_sanrenpuku()
    # realtime_odds.extract_sanrentan()
    # 馬券候補の作成・期待値計算（各自で調整してください）
    predictor = Predictor(race_id=race_id, realtime_odds=realtime_odds)
    predictor.create_prediction_df(pfc.features)
    candidates_tansho = predictor.create_candidates_tansho()
    candidates_umaren = predictor.create_candidates_umaren()
    # candidates_sanrenpuku = predictor.create_candidates_sanrenpuku()
    # candidates_sanrentan = predictor.create_candidates_sanrentan()
    logger.debug(f"candidates_tansho:\n{candidates_tansho.to_string(index=False)}")
    logger.debug(f"candidates_umaren:\n{candidates_umaren.to_string(index=False)}")
    # logger.debug(f"candidates_sanrenpuku:\n{candidates_sanrenpuku.to_string(index=False)}")
    # logger.debug(f"candidates_sanrentan:\n{candidates_sanrentan.to_string(index=False)}")
    # 賭ける馬券の決定例（各自で調整してください）
    bet_df = pd.concat(
        [
            candidates_tansho.query("expect_return > 1.89"),
            candidates_umaren.query("expect_return > 4.0"),
            # candidates_sanrenpuku.query("expect_return > 4"),
            # candidates_sanrentan.query("expect_return > 8"),
        ]
    ).sort_values("expect_return", ascending=False)
    # 投票する馬券の確認
    logger.info(f"bet_df:\n{bet_df.to_string(index=False)}")
    # 投票する馬券の上限数を設定（各自で調整してください）
    limit = 8
    # 投票実行
    if 0 < len(bet_df) < limit and not dev_mode:
        logger.info("auto voting...")
        asyncio.run(
            ipat_voter.vote(
                race_id=race_id,
                bet_df=bet_df,
                auto=True,
                headless=headless,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="自動投票をスケジュール実行するスクリプト"
    )
    parser.add_argument(
        "--kaisai_date",
        type=str,
        help="開催日を指定 (例: 20250524)",
    )
    parser.add_argument(
        "--dev_mode",
        action="store_true",
        default=False,
        help="開発モードで実行する場合は指定",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="ヘッドレスモードで実行する場合は指定",
    )
    args = parser.parse_args()
    kaisai_date = args.kaisai_date
    dev_mode = args.dev_mode
    headless = args.headless
    prepare_horse_tables()
    # 投票システムのセットアップ
    ipat_voter = IPATVoter(kaisai_date=kaisai_date)
    time_table = pd.read_csv(PREDICTION_DIR / f"time_table_{kaisai_date}.csv", sep="\t")
    if dev_mode:
        time_table["post_time"] = [
            (datetime.now() + timedelta(minutes=i + 1)).strftime("%H:%M")
            for i in range(len(time_table))
        ]
    logger.info(time_table)
    scheduler = BlockingScheduler()
    for idx, row in time_table.iterrows():
        post_time = datetime.combine(
            datetime.now().date(), datetime.strptime(row["post_time"], "%H:%M").time()
        )
        if dev_mode:
            run_at = post_time
        else:
            run_at = post_time - timedelta(seconds=270)
        race_id = str(row["race_id"])
        # ここで投票をスケジュール
        scheduler.add_job(
            func=vote,
            run_date=run_at,
            args=[race_id, ipat_voter, dev_mode, headless],
        )
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped")
        scheduler.shutdown()
