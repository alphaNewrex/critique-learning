import ast
import gzip
import json
import re
import time
import urllib.parse
import urllib.request

from retrieval import data

OUT = data.ROOT / "logs/retrieval/steam_genres.json"
UCSD = "https://mcauleylab.ucsd.edu/public_datasets/data/steam/steam_games.json.gz"
EXTRA = re.compile(r"( - .*| DLC .*| (Multiplayer|Single Player|Beta|Demo|Soundtrack)\b.*)$")
EDITION = re.compile(r"(gameoftheyear|goty|edition|definitive|deathinitive|remastered|redux|directorscut|complete|enhanced|gold|special|legacy|steam|hd)+$")


def key(title):
    return EDITION.sub("", re.sub(r"[^a-z0-9]", "", EXTRA.sub("", title.strip()).lower()))


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=60).read()


def store(title):
    time.sleep(1)
    for item in json.loads(get("https://store.steampowered.com/api/storesearch/?cc=us&l=en&term=" + urllib.parse.quote(EXTRA.sub("", title.strip()))))["items"]:
        if key(item["name"]) == key(title):
            time.sleep(1.5)
            details = json.loads(get(f"https://store.steampowered.com/api/appdetails?appids={item['id']}&l=en"))[str(item["id"])]["data"]
            return {"source": "steam store", "name": item["name"], "genres": [g["description"] for g in details.get("genres", [])]}


def main():
    ucsd = {}
    for line in gzip.decompress(get(UCSD)).decode("utf-8").splitlines():
        g = ast.literal_eval(line)
        name = g.get("app_name") or g.get("title")
        if name and g.get("genres"):
            ucsd.setdefault(key(name), {"source": "ucsd", "name": name, "genres": g.get("genres", [])})
    questions, _ = data.load_steam()
    titles = sorted({t for q in questions for t in re.findall(r'"([^"]+)"', q["prompt"].split("Respond only")[0])})
    genres = {}
    for t in titles:
        k = key(t)
        prefix = max((u for u in ucsd if len(u) >= 6 and k.startswith(u)), key=len, default=None)
        genres[t] = ucsd.get(k) or (ucsd[prefix] if prefix else None) or store(t)
    OUT.write_text(json.dumps(genres, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
