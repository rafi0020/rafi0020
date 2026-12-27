"""Render a 12-week public GitHub profile dashboard using only the standard library."""
import json
import os
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from html import escape
from pathlib import Path
from urllib.request import Request, urlopen
from xml.etree import ElementTree

QUERY = """
query Profile($owner: String!, $start: DateTime!, $end: DateTime!, $cursor: String) {
  user(login: $owner) {
    contributionsCollection(from: $start, to: $end) {
      totalCommitContributions
      contributionCalendar { weeks { contributionDays { date contributionCount } } }
    }
    public: repositories(first: 1, ownerAffiliations: [OWNER], privacy: PUBLIC) {
      totalCount
    }
    originals: repositories(first: 40, after: $cursor, ownerAffiliations: [OWNER],
                            privacy: PUBLIC, isFork: false) {
      totalCount
      pageInfo { hasNextPage endCursor }
      nodes {
        languages(first: 100) {
          totalSize
          edges { size node { name } }
        }
      }
    }
  }
}
"""


def query(variables):
    request = Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": QUERY, "variables": variables}).encode(),
        headers={"Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
                 "Content-Type": "application/json", "User-Agent": "profile-dashboard"},
    )
    with urlopen(request, timeout=45) as response:
        result = json.load(response)
    if result.get("errors"):
        raise RuntimeError([entry["message"] for entry in result["errors"]])
    return result["data"]["user"]


def collect(owner, today):
    # Twelve consecutive seven-day periods, excluding the incomplete UTC day.
    start, end = today - timedelta(days=84), today - timedelta(days=1)
    params = {"owner": owner, "start": f"{start}T00:00:00Z",
              "end": f"{end}T23:59:59Z", "cursor": None}
    languages, processed = Counter(), 0
    while True:
        data = query(params)
        repos = data["originals"]
        for repo in repos["nodes"]:
            processed += 1
            breakdown = repo["languages"]
            counted = 0
            for edge in breakdown["edges"]:
                languages[edge["node"]["name"]] += edge["size"]
                counted += edge["size"]
            if counted < breakdown["totalSize"]:
                languages["Other"] += breakdown["totalSize"] - counted
        if not repos["pageInfo"]["hasNextPage"]:
            break
        params["cursor"] = repos["pageInfo"]["endCursor"]
    if processed != repos["totalCount"]:
        raise ValueError("Incomplete repository data")
    activity = data["contributionsCollection"]
    counts = {date.fromisoformat(day["date"]): day["contributionCount"]
              for week in activity["contributionCalendar"]["weeks"]
              for day in week["contributionDays"]}
    daily = [counts[start + timedelta(days=i)] for i in range(84)]
    weekly = [sum(daily[i:i + 7]) for i in range(0, 84, 7)]
    return (start, end, weekly, sum(n > 0 for n in daily),
            activity["totalCommitContributions"], data["public"]["totalCount"],
            processed, languages)


def language_shares(languages):
    # Largest remainders keep the displayed percentages at exactly 100.0%.
    total = sum(languages.values())
    if not total:
        return []
    ranked = sorted(((name, size) for name, size in languages.items()
                     if name != "Other" and size > 0), key=lambda pair: (-pair[1], pair[0]))
    top = ranked[:5]
    rest = total - sum(size for _, size in top)
    if rest:
        top.append(("Other", rest))
    parts = [divmod(size * 1000, total) for _, size in top]
    units = [p[0] for p in parts]
    for i in sorted(range(len(top)), key=lambda i: -parts[i][1])[:1000 - sum(units)]:
        units[i] += 1
    return [(name, amount / 10) for (name, _), amount in zip(top, units)]


def render(data, dark):
    start, end, weekly, active, commits, public, originals, languages = data
    if dark:
        bg, ink, muted, line = "#0d1117", "#f0f6fc", "#a6b6c8", "#303b49"
        blue, bar, peak = "#79b8ff", "#4286d6", "#36c9ab"
        palette = ["#62adff", "#ffa657", "#b397ff", "#f3d566", "#45d2be", "#8091a6"]
    else:
        bg, ink, muted, line = "#ffffff", "#17283b", "#506378", "#d6dfe8"
        blue, bar, peak = "#075ebd", "#5394df", "#078675"
        palette = ["#2476cc", "#e78231", "#8a65d2", "#d5ad25", "#0c998c", "#7e8fa3"]
    shares = language_shares(languages)
    period = f"{start:%d %b %Y} – {end:%d %b %Y}"
    summary = (f"{period} UTC. {sum(weekly)} contributions, {commits} commits, "
               f"{active} active days, {public} public repositories. "
               f"Weekly contributions: {', '.join(map(str, weekly))}. "
               f"Language share by bytes in {originals} non-fork repositories: "
               + ", ".join(f"{name} {value:.1f}%" for name, value in shares))
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="864" height="490" '
           'viewBox="0 0 864 490" role="img" aria-labelledby="title summary">',
           '<title id="title">GitHub activity over the last 12 weeks</title>',
           f'<desc id="summary">{escape(summary)}</desc>',
           '<g font-family="Segoe UI, Helvetica, Arial, sans-serif">']

    def rect(x, y, w, h, fill, radius=0, stroke="none"):
        out.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" '
                   f'rx="{radius}" fill="{fill}" stroke="{stroke}"/>')

    def text(x, y, value, size=16, color=ink, weight=400, align="start"):
        out.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{align}">{escape(str(value))}</text>')

    rect(0.5, 0.5, 863, 489, bg, 16, line)
    metrics = [("Contributions", sum(weekly)), ("Commits", commits),
               ("Active days", active), ("Public repos", public)]
    for i, (label, value) in enumerate(metrics):
        x = 32 + 207 * i
        if i:
            rect(x - 25, 27, 1, 56, line)
        text(x, 39, label, 17, muted, 500)
        text(x, 82, f"{value:,}", 36, blue if i == 0 else ink, 700)
    rect(32, 107, 800, 1, line)
    text(32, 144, "Weekly contributions", 21, ink, 700)
    text(832, 143, period + " UTC", 16, muted, 400, "end")
    high = max(weekly)
    for i, count in enumerate(weekly):
        x = 64 + i * 67
        height = 85 * count / max(1, high)
        if count:
            height = max(4, height)
            rect(x - 20, 272 - height, 40, height, peak if count == high else bar, 4)
        text(x, 262 - height, f"{count:,}", 16, ink if count else muted, 600, "middle")
        week = start + timedelta(weeks=i)
        text(x, 296, f"{week.day} {week:%b}", 15, muted, 400, "middle")
    rect(32, 272, 800, 1, line)
    rect(32, 319, 800, 1, line)
    text(32, 357, "Languages", 21, ink, 700)
    text(832, 356, f"By code bytes across {originals} public non-forks", 16, muted, 400, "end")
    if not shares:
        text(32, 402, "No language data available", 16, muted)
    x = 32
    for i, (name, percentage) in enumerate(shares):
        width = percentage * 8
        rect(x, 376, width, 13, palette[i])
        x += width
        left, base = 32 + (i % 3) * 278, 426 + (i // 3) * 35
        rect(left, base - 12, 12, 12, palette[i], 4)
        label = name if len(name) <= 18 else name[:17] + "…"
        text(left + 21, base, label, 17, ink, 500)
        text(left + 244, base, f"{percentage:.1f}%", 17, muted, 600, "end")
    out.append("</g></svg>")
    svg = "\n".join(out) + "\n"
    ElementTree.fromstring(svg)
    return svg


if __name__ == "__main__":
    stats = collect(os.environ["GITHUB_REPOSITORY_OWNER"], datetime.now(timezone.utc).date())
    for theme in ("light", "dark"):
        Path(f"images/activity-{theme}.svg").write_text(render(stats, theme == "dark"), encoding="utf-8")
