import asyncio

import pandas as pd
from auto_vote import IPATVoter
from extract_odds import RealtimeOdds
from feature_engineering_prediction import PredictionFeatureCreator
from prediction import Predictor

if __name__ == "__main__":
    # 投票システムのセットアップ
    ipat_voter = IPATVoter(kaisai_date="20250510")
    # 対象レースの選択
    race_id = "202505020512"
    # 特徴量作成
    pfc = PredictionFeatureCreator(race_id=race_id)
    pfc.create_features()
    # オッズ取得
    realtime_odds = RealtimeOdds(race_id=race_id)
    asyncio.run(realtime_odds.scrape_html())
    realtime_odds.extract_tansho()
    realtime_odds.extract_umaren()
    realtime_odds.extract_sanrenpuku()
    realtime_odds.extract_sanrentan()
    # 馬券候補の作成・期待値計算
    predictor = Predictor(race_id=race_id, realtime_odds=realtime_odds)
    predictor.create_prediction_df(pfc.features)
    candidates_tansho = predictor.create_candidates_tansho()
    candidates_umaren = predictor.create_candidates_umaren()
    candidates_sanrenpuku = predictor.create_candidates_sanrenpuku()
    candidates_sanrentan = predictor.create_candidates_sanrentan()
    # 賭ける馬券の決定例
    # 安全のため、単勝以外は閾値を高めに設定しているので、各自で調整してください。
    bet_df = pd.concat(
        [
            candidates_tansho.query("expect_return > 1"),
            candidates_umaren.query("expect_return > 10"),
            candidates_sanrenpuku.query("expect_return > 10"),
            candidates_sanrentan.query("expect_return > 10"),
        ]
    )
    # 投票する馬券の上限数を設定
    limit = 30
    # 投票実行
    if 0 < len(bet_df) < limit:
        print("auto voting...")
        asyncio.run(
            ipat_voter.vote(
                race_id=race_id,
                bet_df=bet_df,
                auto=False,  # 自動投票を行う場合はTrueにする
                headless=False,
            )
        )
    # 投票した馬券の確認
    print(bet_df.sort_values("expect_return", ascending=False))
