import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup
from playwright.async_api import async_playwright

DATA_DIR = Path("..", "data")
HTML_DIR = DATA_DIR / "html"
TABLE_DIR = Path("..", "data", "table")
PLACE_MAPPING = {
    1: "札幌",
    2: "函館",
    3: "福島",
    4: "新潟",
    5: "東京",
    6: "中山",
    7: "中京",
    8: "京都",
    9: "阪神",
    10: "小倉",
}
# サイト上の馬券種名とキーの対応付け
BET_TYPE_MAPPING = {
    "単勝・複勝": "tanpuku",
    "枠連": "wakuren",
    "馬連": "umaren",
    "ワイド": "wide",
    "馬単": "umatan",
    "3連複": "sanrenpuku",
    "連複": "sanrenpuku",  # 表記揺れに対応
    "3連単": "sanrentan",
    "連単": "sanrentan",  # 表記揺れに対応
}


class RealtimeOdds:
    """
    実際の購入時に使用するオッズを取得するためのクラス。
    """

    def __init__(
        self,
        race_id: str,
    ):
        self.race_id = race_id
        self.htmls = {}

    async def scrape_html(
        self,
        skip_bet_types: list[str] = ["wakuren", "wide"],
        headless: bool = True,
        delay_time: int = 1000,
    ) -> None:
        """
        レースIDを指定してJRA公式サイトからオッズページのHTMLを取得する関数。

        Parameters
        --------
        skip_bet_types : list[str], optional
            スキップする馬券種のリスト。デフォルトは["wakuren", "wide"]
        headless : bool, optional
            ブラウザをヘッドレスモードで実行するかどうか。デフォルトはTrue
        delay_time : int, optional
            ページ遷移時の遅延時間（ミリ秒）。デフォルトは1000

        Returns
        --------
        None
            結果はインスタンス変数 self.htmls に辞書形式で格納される。
        """
        async with async_playwright() as playwright:
            kaisai_name = (
                f"{int(self.race_id[6:8])}回"
                + f"{PLACE_MAPPING[int(self.race_id[4:6])]}"
                + f"{int(self.race_id[8:10])}日"
            )
            race_name = f"{int(self.race_id[10:12])}レース"
            browser = await playwright.chromium.launch(headless=headless)
            context = await browser.new_context()
            page = await context.new_page()
            try:
                await page.goto("https://www.jra.go.jp/keiba/")
                await page.get_by_role("link", name="オッズ", exact=True).click(
                    delay=delay_time
                )
                await page.wait_for_load_state("domcontentloaded")
                kaisai_link = page.get_by_role("link", name=kaisai_name)
                if await kaisai_link.count() > 0:
                    await kaisai_link.click(delay=delay_time)
                    await page.get_by_role("link", name=race_name, exact=True).click(
                        delay=delay_time
                    )
                else:
                    # オッズページにリンクが存在しない場合、レース結果ページから遷移させる
                    await page.get_by_role("link", name="レース結果").click(
                        delay=delay_time
                    )
                    await page.get_by_role("link", name=kaisai_name).click(
                        delay=delay_time
                    )
                    await page.get_by_role("link", name=race_name, exact=True).click(
                        delay=delay_time
                    )
                    await page.locator("#race_result").get_by_role(
                        "link", name="オッズ"
                    ).click(delay=delay_time)
                nav_pills = page.locator("ul.nav.pills")
                await page.wait_for_load_state("domcontentloaded")
                bet_type_items = nav_pills.locator("li")
                for i in range(await bet_type_items.count()):
                    bet_item = bet_type_items.nth(i)
                    bet_link = bet_item.locator("a")
                    bet_type_name = await bet_link.inner_text()
                    bet_type = BET_TYPE_MAPPING[bet_type_name]
                    if bet_type in skip_bet_types:
                        continue
                    await bet_link.click()
                    await page.wait_for_load_state("domcontentloaded")
                    html = await page.content()
                    self.htmls[bet_type] = html
            finally:
                await context.close()
                await browser.close()

    def extract_tansho(self) -> None:
        """
        単勝オッズのHTMLを解析し、{馬番: オッズ}の辞書をself.tanshoに保存する。
        self.htmls["tanpuku"]に保存されたHTMLを解析対象とする。
        """
        soup = BeautifulSoup(self.htmls["tanpuku"], "lxml")
        # 単勝・複勝オッズテーブルを取得
        odds_table = soup.select_one("table.tanpuku")
        # テーブルの行を取得
        rows = odds_table.select("tbody tr")
        odds_data = {}
        for row in rows:
            # 馬番を取得
            umaban_elem = row.select_one("td.num")
            if not umaban_elem:
                print(f"No <td.num>")
                continue
            umaban = umaban_elem.text.strip()
            # 単勝オッズを取得
            tan_odds_elem = row.select_one("td.odds_tan")
            if not tan_odds_elem:
                print(f"No <td.odds_tan>")
                continue
            tan_odds = tan_odds_elem.text.strip().replace(",", "")
            try:
                odds_data[int(umaban)] = float(tan_odds)
            except ValueError:
                pass
        self.tansho = odds_data

    def extract_umaren(self) -> None:
        """
        馬連オッズのHTMLを解析し、{馬番の組み合わせ: オッズ}の辞書をself.umarenに保存する。
        self.htmls["umaren"]に保存されたHTMLを解析対象とする。
        """
        soup = BeautifulSoup(self.htmls["umaren"], "lxml")
        odds_data = {}
        list_blocks = soup.select("ul.umaren_list")
        for list_block in list_blocks:
            table_elements = list_block.select("li")
            for table_element in table_elements:
                # テーブルのキャプションから第一馬番を取得
                caption = table_element.select_one("caption")
                if not caption:
                    print(f"No <caption>")
                    continue
                first_horse = caption.text.strip()
                rows = table_element.select("tbody tr")
                for row in rows:
                    second_horse_elem = row.select_one("th")
                    if not second_horse_elem:
                        print(f"No <th>")
                        continue
                    second_horse = second_horse_elem.text.strip()
                    odds_td = row.select_one("td")
                    if not odds_td:
                        print(f"No <td>")
                        continue
                    odds_text = odds_td.text.strip().replace(",", "")
                    kumi = f"{first_horse.zfill(2)},{second_horse.zfill(2)}"
                    try:
                        odds_data[kumi] = float(odds_text)
                    except ValueError:
                        pass
        self.umaren = odds_data

    def extract_umatan(self) -> None:
        """
        馬単オッズのHTMLを解析し、{馬番の組み合わせ: オッズ}の辞書をself.umatanに保存する。
        self.htmls["umatan"]に保存されたHTMLを解析対象とする。
        """
        soup = BeautifulSoup(self.htmls["umatan"], "lxml")
        odds_data = {}
        list_blocks = soup.select("ul.umatan_list")
        for list_block in list_blocks:
            table_elements = list_block.select("li")
            for table_element in table_elements:
                # テーブルのキャプションから1着馬番を取得
                caption = table_element.select_one("caption")
                if not caption:
                    print(f"No <caption>")
                    continue
                first_horse = caption.text.strip()
                rows = table_element.select("tbody tr")
                for row in rows:
                    second_horse_element = row.select_one("th")
                    if not second_horse_element:
                        print(f"No <th>")
                        continue
                    second_horse = second_horse_element.text.strip()
                    odds_td = row.select_one("td")
                    if not odds_td:
                        print(f"No <td>")
                        continue
                    odds_text = odds_td.text.strip().replace(",", "")
                    # 組み合わせの作成（2桁,2桁の形式）
                    kumi = f"{first_horse.zfill(2)},{second_horse.zfill(2)}"
                    try:
                        odds_data[kumi] = float(odds_text)
                    except ValueError:
                        pass
        self.umatan = odds_data

    def extract_sanrenpuku(self) -> None:
        """
        3連複オッズのHTMLを解析し、{馬番の組み合わせ: オッズ}の辞書をself.sanrenpukuに保存する。
        self.htmls["sanrenpuku"]に保存されたHTMLを解析対象とする。
        """
        soup = BeautifulSoup(self.htmls["sanrenpuku"], "lxml")
        odds_data = {}
        fuku3_units = soup.select("div.fuku3_unit")
        for unit in fuku3_units:
            # 1頭目の馬番を取得
            first_horse_elem = unit.select_one("h4 span.inner span.num")
            if not first_horse_elem:
                print(f"No <span.num>")
                continue
            first_horse = first_horse_elem.text.strip()
            list_blocks = unit.select("ul.fuku3_list")
            for list_block in list_blocks:
                list_items = list_block.select("li")
                for item in list_items:
                    # 2頭目の馬番を取得
                    caption = item.select_one("table caption")
                    if not caption:
                        print(f"No <caption>")
                        continue
                    caption_text = caption.text
                    second_horse_match = re.search(r"(\d+)-(\d+)", caption_text)
                    if not second_horse_match:
                        print(f"No match")
                        continue
                    second_horse = second_horse_match.group(2)
                    rows = item.select("table tbody tr")
                    for row in rows:
                        # 3頭目の馬番を取得
                        third_horse_elem = row.select_one("th")
                        if not third_horse_elem:
                            print(f"No <th>")
                            continue
                        third_horse = third_horse_elem.text.strip()
                        # オッズを取得
                        odds_td = row.select_one("td")
                        if not odds_td:
                            print(f"No <td>")
                            continue
                        odds_text = odds_td.text.strip().replace(",", "")
                        # 組み合わせの作成（2桁,2桁,2桁の形式）
                        kumi = f"{first_horse.zfill(2)},{second_horse.zfill(2)},{third_horse.zfill(2)}"
                        try:
                            odds_data[kumi] = float(odds_text)
                        except ValueError:
                            pass
        self.sanrenpuku = odds_data

    def extract_sanrentan(self) -> None:
        """
        3連単オッズのHTMLを解析し、{馬番の組み合わせ: オッズ}の辞書をself.sanrentanに保存する。
        self.htmls["sanrentan"]に保存されたHTMLを解析対象とする。
        """
        soup = BeautifulSoup(self.htmls["sanrentan"], "lxml")
        odds_data = {}
        tan3_units = soup.select("div.tan3_unit")
        for unit in tan3_units:
            # 1着馬の番号を取得
            first_horse_elem = unit.select_one("span.num")
            if not first_horse_elem:
                print(f"No <span.num>")
                continue
            first_horse = first_horse_elem.text.strip()
            list_blocks = unit.select("ul.tan3_list")
            for list_block in list_blocks:
                list_items = list_block.select("li")
                for item in list_items:
                    # 2着馬の番号を取得
                    second_horse_elem = item.select_one(
                        "div.p_line:nth-of-type(2) div.num"
                    )
                    if not second_horse_elem:
                        print(f"No <div.num>")
                        continue
                    second_horse = second_horse_elem.text.strip()
                    rows = item.select("table.tan3 tbody tr")
                    for row in rows:
                        # 3着馬の番号を取得
                        third_horse_elem = row.select_one("th")
                        if not third_horse_elem:
                            print(f"No <th>")
                            continue
                        third_horse = third_horse_elem.text.strip()
                        # オッズ値を取得
                        odds_td = row.select_one("td")
                        if not odds_td:
                            print(f"No <td>")
                            continue
                        odds_text = odds_td.text.strip().replace(",", "")
                        kumi = f"{first_horse.zfill(2)},{second_horse.zfill(2)},{third_horse.zfill(2)}"
                        try:
                            odds_data[kumi] = float(odds_text)
                        except ValueError:
                            pass
        self.sanrentan = odds_data
