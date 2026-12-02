from datetime import datetime
import os
import re
import time
import pandas as pd
import requests

OUTPUT_DIR = "data"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "steam_games_2020_2024_all.xlsx")

headers = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML,"
        " like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

cookies = {
    "birthtime": "283996801",
    "mature_content": "1",
    "lastagecheckage": "1-January-1979",
}


def get_all_candidate_appids():
  """分页遍历 SteamSpy 接口，获取全量游戏候选 App ID 列表"""
  print("正在扫描 SteamSpy 获取全量候选游戏 App ID 列表...")
  app_ids = []
  page = 0

  while True:
    url = f"https://steamspy.com/api.php?request=all&page={page}"
    try:
      resp = requests.get(url, headers=headers, timeout=15)
      if resp.status_code == 200:
        data = resp.json()
        if not data or not isinstance(data, dict):
          break
        page_aids = [int(k) for k in data.keys() if k.isdigit()]
        if not page_aids:
          break
        app_ids.extend(page_aids)
        print(f"  已索引第 {page} 页，累计候选游戏: {len(app_ids)} 款...")
        page += 1
      else:
        print(f"  ⚠️ 页面 {page} 请求返回状态码: {resp.status_code}")
        break
    except Exception as e:
      print(f"  ⚠️ 遍历终止或遇到异常: {e}")
      break

    time.sleep(1.2)  # 分页抓取间隔

  print(f"\n✅ 全量扫描完毕，共获取 {len(app_ids)} 款游戏候选 ID。\n")
  return app_ids


def parse_year_from_text(date_str):
  """从发售日期文本中提取 4 位年份"""
  if not date_str:
    return None
  match = re.search(r"\b(19\d{2}|20\d{2})\b", str(date_str))
  return int(match.group(1)) if match else None


def get_earliest_steam_review_year(appid):
  """通过 Steam 购买评测（排除赠码/测试码）获取最早面向普通玩家 EA/购买上线的年份"""
  # purchase_type=steam 保证只看普通玩家付费购买入库的评测
  review_url = (
      f"https://store.steampowered.com/appreviews/{appid}?"
      "json=1&purchase_type=steam&num_per_page=1&filter=all&language=all"
  )
  try:
    resp = requests.get(review_url, headers=headers, timeout=8)
    if resp.status_code == 200:
      rev_data = resp.json()
      reviews = rev_data.get("reviews", [])
      if reviews:
        earliest_ts = reviews[0].get("timestamp_created")
        if earliest_ts:
          return datetime.fromtimestamp(earliest_ts).year
  except Exception:
    pass
  return None


def fetch_game_detail(appid):
  # ----------------------------------------------------
  # 1. 请求 Steam 官方 Storefront API
  # ----------------------------------------------------
  steam_url = f"https://store.steampowered.com/api/appdetails?appids={appid}&cc=us&l=en"
  info = None
  real_appid = appid

  try:
    resp_steam = requests.get(
        steam_url, headers=headers, cookies=cookies, timeout=10
    )
    if resp_steam.status_code == 200:
      data_steam = resp_steam.json()
      if data_steam and isinstance(data_steam, dict):
        first_key = list(data_steam.keys())[0]
        app_data = data_steam[first_key]
        if app_data and app_data.get("success"):
          info = app_data.get("data", {})
          real_appid = info.get("steam_appid", appid)
    elif resp_steam.status_code == 429:
      print("  🚨 触发 Steam 429 限流，强制休眠 20 秒...")
      time.sleep(20)
      return None
  except Exception:
    return None

  if not info:
    return None

  # ----------------------------------------------------
  # 2. 发售与 EA 双重时间范围判定 (2020-2024)
  # ----------------------------------------------------
  release_date_str = info.get("release_date", {}).get("date", "")
  official_year = parse_year_from_text(release_date_str)

  is_target_period = False
  earliest_playable_year = official_year

  # 判定 A：官方当前标注的发售日落在 2020-2024
  if official_year and (2020 <= official_year <= 2024):
    is_target_period = True
  else:
    # 判定 B：官方发售日不在区间（比如是老游戏转正或新EA），探查其最早购买评测年份（EA上线时间）
    detected_earliest = get_earliest_steam_review_year(real_appid)
    if detected_earliest and (2020 <= detected_earliest <= 2024):
      is_target_period = True
      earliest_playable_year = detected_earliest

  # 两个维度均不在 2020-2024，直接排除
  if not is_target_period:
    return None

  time.sleep(1.2)  # 接口间隔

  # ----------------------------------------------------
  # 3. SteamSpy 标签与重玩机制提取
  # ----------------------------------------------------
  spy_url = f"https://steamspy.com/api.php?request=appdetails&appid={real_appid}"
  spy_tags = {}
  try:
    resp_spy = requests.get(spy_url, headers=headers, timeout=10)
    if resp_spy.status_code == 200:
      spy_data = resp_spy.json()
      if isinstance(spy_data, dict) and spy_data.get("tags"):
        spy_tags = spy_data.get("tags")
  except Exception:
    pass

  # 提取 Top 10 Tags
  if spy_tags:
    sorted_tags = sorted(spy_tags.items(), key=lambda x: x[1], reverse=True)[
        :10
    ]
    top_10_tags_str = "; ".join([tag for tag, count in sorted_tags])
  else:
    top_10_tags_str = ""

  cats = [
      c.get("description", "")
      for c in info.get("categories", [])
      if "description" in c
  ]
  genres = [
      g.get("description", "")
      for g in info.get("genres", [])
      if "description" in g
  ]

  is_free = info.get("is_free", False)
  initial_price = 0.0
  if not is_free and info.get("price_overview"):
    initial_price = info["price_overview"].get("initial", 0) / 100.0

  raw_lang = info.get("supported_languages", "")
  clean_lang = re.sub(r"<.*?>", "", raw_lang)
  lang_count = len([l.strip() for l in clean_lang.split(",") if l.strip()])

  return {
      "app_id": real_appid,
      "name": info.get("name"),
      "release_year": (
          official_year
          if (official_year and 2020 <= official_year <= 2024)
          else earliest_playable_year
      ),
      "official_release_date": release_date_str,
      "earliest_playable_year": earliest_playable_year,
      "is_free": is_free,
      "initial_price_usd": initial_price,
      "is_early_access": "Early Access" in genres,
      "is_singleplayer": "Single-player" in cats,
      "is_multiplayer": any(
          m in cats
          for m in ["Multi-player", "Online Multi-Player", "PvP", "Online PvP"]
      ),
      "is_coop": any(m in cats for m in ["Co-op", "Online Co-op"]),
      "primary_genres": "; ".join(genres),
      "top_10_tags": top_10_tags_str,
      "tag_roguelike": spy_tags.get("Roguelike", 0)
      + spy_tags.get("Rogue-lite", 0),
      "tag_sandbox_building": spy_tags.get("Sandbox", 0)
      + spy_tags.get("Building", 0),
      "dlc_count": len(info.get("dlc", [])),
      "achievement_count": info.get("achievements", {}).get("total", 0),
      "has_workshop": "Steam Workshop" in cats,
      "language_count": lang_count,
      "has_full_controller": info.get("controller_support") == "full",
      "developers": "; ".join(info.get("developers", [])),
      "publishers": "; ".join(info.get("publishers", [])),
  }


def main():
  os.makedirs(OUTPUT_DIR, exist_ok=True)

  # 断点续传支持：检查是否已存在抓取部分的文件
  existing_appids = set()
  records = []

  if os.path.exists(OUTPUT_FILE):
    try:
      df_existing = pd.read_excel(OUTPUT_FILE, engine="openpyxl")
      if not df_existing.empty and "app_id" in df_existing.columns:
        existing_appids = set(df_existing["app_id"].tolist())
        records = df_existing.to_dict("records")
        print(f"📖 检测到历史文件，已恢复 {len(existing_appids)} 款已抓取游戏。")
    except Exception as e:
      print(f"读取历史文件跳过: {e}")

  all_candidate_ids = get_all_candidate_appids()
  print(f"🎯 开始执行 2020-2024 年全量游戏数据采集...")

  for count, aid in enumerate(all_candidate_ids, start=1):
    if aid in existing_appids:
      continue  # 已抓过的直接跳过

    data = fetch_game_detail(aid)
    if data:
      records.append(data)
      existing_appids.add(data["app_id"])
      print(
          f"[{len(records)}] ✅ 录入: {data['name']} (年份:"
          f" {data['release_year']}) | 价格: ${data['initial_price_usd']} |"
          f" EA状态: {data['is_early_access']}"
      )

      # 每收集 15 条增量更新保存一次 Excel，防止意外丢失
      if len(records) % 15 == 0:
        pd.DataFrame(records).to_excel(
            OUTPUT_FILE, index=False, engine="openpyxl"
        )
        print(f"  💾 数据已实时增量保存至 Excel (累计: {len(records)} 款)")

    # 循环休眠 1.8 秒维持稳定频控
    time.sleep(1.8)

  # 最终全量保存
  if records:
    df = pd.DataFrame(records)
    df.to_excel(OUTPUT_FILE, index=False, engine="openpyxl")
    print("\n" + "=" * 70)
    print(f"🎉 全量采集结束！文件已保存至: {os.path.abspath(OUTPUT_FILE)}")
    print(f"总计录入 {len(df)} 款 2020-2024 年上架/转正的游戏。")
    print("=" * 70)


if __name__ == "__main__":
  main()