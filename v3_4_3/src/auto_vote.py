import asyncio
import os
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv
from playwright.async_api import async_playwright

load_dotenv()
INET_ID = os.getenv("INET_ID")
USER_ID = os.getenv("USER_ID")
PASSWORD = os.getenv("PASSWORD")
P_ARS = os.getenv("P_ARS")

PLACE_DICT = {
    "01": "札幌",
    "02": "函館",
    "03": "福島",
    "04": "新潟",
    "05": "東京",
    "06": "中山",
    "07": "中京",
    "08": "京都",
    "09": "阪神",
    "10": "小倉",
}


class IPATVoter:
    def __init__(self, kaisai_date: str):
        """
        IPATを使って馬券を購入するクラス

        Parameters
        ----------
        kaisai_date : str
            開催日 YYYYMMDD
        """
        self.kaisai_date = kaisai_date
        self.weekday = self._get_weekday(kaisai_date)

    def _get_weekday(self, kaisai_date: str) -> str:
        """
        開催日から曜日を日本語で取得する

        Parameters
        ----------
        kaisai_date : str
            開催日 YYYYMMDD

        Returns
        -------
        str
            曜日の日本語表記 (月, 火, 水, 木, 金, 土, 日)
        """
        weekday_jp = ["月", "火", "水", "木", "金", "土", "日"]
        date = datetime.strptime(kaisai_date, "%Y%m%d")
        return weekday_jp[date.weekday()]

    async def _login(self, page):
        """
        IPATにログインする

        Parameters
        ----------
        page : Page
            Playwrightのページオブジェクト
        """
        await page.goto("https://www.ipat.jra.go.jp/")
        await page.get_by_role("textbox").fill(INET_ID)
        await page.get_by_role("link", name="ログイン").click()
        await page.locator('input[name="i"]').fill(USER_ID)
        await page.locator('input[name="p"]').fill(PASSWORD)
        await page.locator('input[name="r"]').fill(P_ARS)
        await page.get_by_role("link", name="ネット投票メニューへ").click()
        await page.get_by_role("button", name="通常 投票").click()

    async def _select_race(self, page, race_id: str):
        """
        投票するレースを選択する

        Parameters
        ----------
        page : Page
            Playwrightのページオブジェクト
        race_id : str
            レースID（例：202406020301）
        """
        place_name = PLACE_DICT[race_id[4:6]]
        race_num = int(race_id[10:12])
        await page.get_by_role("button", name=f"{place_name}（{self.weekday}）").click()
        # 「2R」であれば「12R」もマッチしてしまうので、最初の要素に絞ってクリック
        await page.get_by_role("button", name=f"{race_num}R").first.click()

    async def _register_bet(
        self,
        page,
        bet_type: str,
        umaban: list[int],
        bet_amount: int,
    ):
        """
        馬券の種類、馬番、金額を設定する

        Parameters
        ----------
        page : Page
            Playwrightのページオブジェクト
        bet_type : str
            馬券種（単勝、複勝、馬連、ワイド、馬単、３連複、３連単）
        umaban : list[int]
            馬番のリスト（馬券種によって必要な頭数が異なる）
        bet_amount : int
            購入金額（100円単位）

        Raises
        ------
        ValueError
            馬券種と馬番の組み合わせが正しくない場合
        """
        if bet_type == "単勝":
            await page.get_by_label("式別").select_option(label=bet_type)
            if len(umaban) != 1:
                raise ValueError("単勝は1頭の馬番を指定してください")
            await page.locator(
                f"tr:nth-child({umaban[0]}) > .racer-first > label > .check"
            ).click()
        elif bet_type == "複勝":
            await page.get_by_label("式別").select_option(label=bet_type)
            if len(umaban) != 1:
                raise ValueError("複勝は1頭の馬番を指定してください")
            await page.locator(
                f"tr:nth-child({umaban[0]}) > .racer-first > label > .check"
            ).click()
        elif bet_type == "馬連":
            await page.get_by_label("式別").select_option(label=bet_type)
            if len(umaban) != 2:
                raise ValueError("馬連は2頭の馬番を指定してください")
            await page.locator(
                f"tr:nth-child({umaban[0]}) > .racer-first > label > .check"
            ).click()
            await page.locator(
                f"tr:nth-child({umaban[1]}) > .racer-first > label > .check"
            ).click()
        elif bet_type == "ワイド":
            await page.get_by_label("式別").select_option(label=bet_type)
            if len(umaban) != 2:
                raise ValueError("ワイドは2頭の馬番を指定してください")
            await page.locator(
                f"tr:nth-child({umaban[0]}) > .racer-first > label > .check"
            ).click()
            await page.locator(
                f"tr:nth-child({umaban[1]}) > .racer-first > label > .check"
            ).click()
        elif bet_type == "馬単":
            await page.get_by_label("式別").select_option(label=bet_type)
            if len(umaban) != 2:
                raise ValueError("馬単は2頭の馬番を指定してください")
            await page.locator(
                f"tr:nth-child({umaban[0]}) > .racer-first > label > .check"
            ).click()
            await page.locator(
                f"tr:nth-child({umaban[1]}) > .racer-second > label > .check"
            ).click()
        elif bet_type in ["３連複", "3連複", "三連複"]:
            await page.get_by_label("式別").select_option(label="３連複")
            if len(umaban) != 3:
                raise ValueError("３連複は3頭の馬番を指定してください")
            await page.locator(
                f"tr:nth-child({umaban[0]}) > .racer-first > label > .check"
            ).click()
            await page.locator(
                f"tr:nth-child({umaban[1]}) > .racer-first > label > .check"
            ).click()
            await page.locator(
                f"tr:nth-child({umaban[2]}) > .racer-first > label > .check"
            ).click()
        elif bet_type in ["３連単", "3連単", "三連単"]:
            await page.get_by_label("式別").select_option(label="３連単")
            if len(umaban) != 3:
                raise ValueError("３連単は3頭の馬番を指定してください")
            await page.locator(
                f"tr:nth-child({umaban[0]}) > .racer-first > label > .check"
            ).click()
            await page.locator(
                f"tr:nth-child({umaban[1]}) > .racer-second > label > .check"
            ).click()
            await page.locator(
                f"tr:nth-child({umaban[2]}) > .racer-third > label > .check"
            ).click()
        else:
            raise ValueError("不正な馬券種です")
        bet_unit = bet_amount // 100
        await page.get_by_role("textbox", name="円").fill(str(bet_unit))
        await page.get_by_role("button", name="セット", exact=True).click()

    async def vote_single(
        self,
        race_id: str,
        bet_type: str,
        umaban: list[int],
        bet_amount: int,
        auto: bool = False,
        headless: bool = True,
    ):
        """
        単一の馬券を購入する

        Parameters
        ----------
        race_id : str
            レースID（例：202406020301）
        bet_type : str
            馬券種（単勝、複勝、馬連、ワイド、馬単、３連複、３連単）
        umaban : list[int]
            馬番のリスト（馬券種によって必要な頭数が異なる）
        bet_amount : int
            購入金額（100円単位）
        auto : bool, optional
            Falseの場合は最後の購入ボタンを手動で押す、by default False
        headless : bool, optional
            Trueの場合はブラウザを非表示で実行、by default True
        """
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=headless and auto)
            context = await browser.new_context()
            page = await context.new_page()
            await self._login(page)
            await self._select_race(page, race_id)
            await self._register_bet(page, bet_type, umaban, bet_amount)
            await page.get_by_role("button", name="入力終了").click()
            await page.get_by_role(
                "cell", name="合計金額入力： 円 金額セット用テンキ―"
            ).get_by_role("textbox").fill(str(bet_amount))
            if auto:
                await page.get_by_role("button", name="購入する").click()
                await page.get_by_role("button", name="OK").click()
            else:
                await asyncio.to_thread(
                    input, "投票が完了したらEnterを押してください："
                )
            await context.close()
            await browser.close()

    async def vote(
        self,
        race_id: str,
        bet_df: pd.DataFrame,
        auto: bool = False,
        headless: bool = True,
    ):
        """
        1レースの投票をまとめて行うメソッド

        Parameters
        ----------
        race_id : str
            レースID（例：202406020301）
        bet_df : pd.DataFrame
            以下のカラムを持つDataFrame:
            - bet_type: 馬券種 (例：'単勝')
            - umaban: 購入する馬番のリスト（例：[1, 2]）
            - amount: 購入金額（例：1000）
        auto : bool, optional
            Falseの場合は最後の購入ボタンを手動で押す、by default False
        headless : bool, optional
            Trueの場合はブラウザを非表示で実行、by default True
        """
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=headless and auto)
            context = await browser.new_context()
            page = await context.new_page()
            await self._login(page)
            await self._select_race(page, race_id)
            for _, row in bet_df.iterrows():
                bet_type = row["bet_type"]
                umaban = row["umaban"]
                bet_amount = row["amount"]
                await self._register_bet(page, bet_type, umaban, bet_amount)
                await asyncio.sleep(1)
            await page.get_by_role("button", name="入力終了").click()
            bet_amount = bet_df["amount"].sum()
            await page.get_by_role(
                "cell", name="合計金額入力： 円 金額セット用テンキ―"
            ).get_by_role("textbox").fill(str(bet_amount))
            if auto:
                await page.get_by_role("button", name="購入する").click()
                await page.get_by_role("button", name="OK").click()
                # 購入完了まで待機
                await asyncio.sleep(3)
            else:
                await asyncio.to_thread(
                    input, "投票が完了したらEnterを押してください："
                )
            await context.close()
            await browser.close()


# 実行例
if __name__ == "__main__":
    ipat_voter = IPATVoter(kaisai_date="20250503")
    # 単一馬券の場合
    asyncio.run(
        ipat_voter.vote_single(
            race_id="202505020301",
            bet_type="ワイド",
            umaban=[3, 1],
            bet_amount=100,
            auto=False,
            headless=False,
        )
    )
    # 複数馬券の場合
    bet_data = {
        "bet_type": ["３連単", "馬単", "単勝", "３連複", "ワイド"],
        "umaban": [[10, 1, 5], [3, 7], [2], [2, 3, 7], [1, 2]],
        "amount": [100, 100, 100, 200, 300],
    }
    sample_df = pd.DataFrame(bet_data)
    print(sample_df)
    asyncio.run(
        ipat_voter.vote(
            race_id="202505020301",
            bet_df=sample_df,
            auto=False,
            headless=False,
        )
    )
