"""Measure live page availability and record manually observed demo results."""

import argparse
import csv
from datetime import datetime, timezone
from html import escape
from html.parser import HTMLParser
from http.client import HTTPException
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener


DEFAULT_MANIFEST = Path(__file__).with_name("benchmarks") / "live_sites.json"
MAX_HTML_BYTES = 64 * 1024
OUTCOMES = {"passed", "failed", "blocked", "unavailable"}


class TitleParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_title = False
        self.finished = False
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs) -> None:
        if tag == "title" and not self.finished:
            self.in_title = True

    def handle_endtag(self, tag) -> None:
        if tag == "title" and self.in_title:
            self.in_title = False
            self.finished = True

    def handle_data(self, data) -> None:
        if self.in_title:
            self.parts.append(data)


def https_url(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme == "https" and bool(parts.hostname) and parts.username is None


class HTTPSRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not https_url(newurl):
            raise HTTPError(req.full_url, code, "Refused a non-HTTPS redirect", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def load_sites(manifest: Path) -> list[dict]:
    entries = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("The manifest must contain a nonempty list of sites.")
    names = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each manifest entry must be an object.")
        name, url, kind = (entry.get(key) for key in ("name", "url", "kind"))
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Site names must be nonempty and unique.")
        if not isinstance(url, str) or not https_url(url):
            raise ValueError(f"{name} requires an HTTPS URL without credentials.")
        if kind not in ("interactive", "documentation"):
            raise ValueError(f"{name} requires an interactive or documentation kind.")
        names.add(name)
    return entries


def load_manual_results(path: Path | None, sites: list[dict]) -> dict[str, list[dict]]:
    allowed = {site["name"] for site in sites if site["kind"] == "interactive"}
    results = {}
    if path is None:
        return results
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not rows.fieldnames or not {"site", "outcome", "seconds"} <= set(rows.fieldnames):
            raise ValueError("The results CSV needs site, outcome, and seconds columns.")
        for row in rows:
            name, outcome = row["site"], row["outcome"]
            if name not in allowed or outcome not in OUTCOMES:
                raise ValueError(f"CSV line {rows.line_num} has an invalid site or outcome.")
            seconds = float(row["seconds"]) if row["seconds"] else None
            if seconds is not None and not 0 <= seconds < float("inf"):
                raise ValueError(f"CSV line {rows.line_num} has invalid seconds.")
            results.setdefault(name, []).append({"outcome": outcome, "seconds": seconds})
    return results


def probe(site: dict, timeout: float) -> dict:
    opener = build_opener(HTTPSRedirectHandler())
    started = perf_counter()
    result = {
        "name": site["name"], "url": site["url"], "kind": site["kind"],
        "final_url": None, "http_status": None, "headers_ms": None,
        "title": None, "error": None,
    }
    try:
        try:
            response = opener.open(site["url"], timeout=timeout)
        except HTTPError as error:
            response = error
        with response:
            result.update(final_url=response.geturl(), http_status=response.status,
                          headers_ms=round((perf_counter() - started) * 1000, 1))
            if response.headers.get_content_type() == "text/html":
                parser = TitleParser()
                content = response.read(MAX_HTML_BYTES)
                charset = response.headers.get_content_charset() or "utf-8"
                try:
                    html = content.decode(charset, errors="replace")
                except LookupError:
                    html = content.decode("utf-8", errors="replace")
                parser.feed(html)
                result["title"] = " ".join("".join(parser.parts).split()) or None
    except (OSError, HTTPException) as error:
        result["error"] = str(error)
    return result


def summarize(rows: list[dict]) -> dict:
    successful = [row for row in rows if 200 <= (row["http_status"] or 0) < 300]
    latency = [row["headers_ms"] for row in successful]
    trials = [trial for row in rows for trial in row["manual_trials"]]
    return {
        "successful_http_responses": len(successful),
        "sites": len(rows),
        "median_successful_headers_ms": round(median(latency), 1) if latency else None,
        "manual_trials": len(trials),
        "manual_passes": sum(trial["outcome"] == "passed" for trial in trials),
    }


def render_report(rows: list[dict], summary: dict, timestamp: str) -> str:
    items = []
    for row in rows:
        status = row["http_status"] if row["http_status"] is not None else "Unavailable"
        latency = f'{row["headers_ms"]:.1f} ms' if row["headers_ms"] is not None else "—"
        title = row["title"] or row["error"] or "—"
        trials = row["manual_trials"]
        if row["kind"] == "documentation":
            manual = "Documentation"
        elif not trials:
            manual = "Pending"
        else:
            passed = sum(trial["outcome"] == "passed" for trial in trials)
            manual = f"{passed}/{len(trials)} passed"
        items.append(
            f'<tr><th scope="row"><a href="{escape(row["url"])}">{escape(row["name"])}</a>'
            f'<small>{escape(title)}</small></th><td>{status}</td><td>{latency}</td>'
            f'<td>{manual}</td></tr>'
        )
    successful = summary["successful_http_responses"]
    total = summary["sites"]
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Live CAPTCHA benchmark</title>
<style>
:root {{color-scheme:light;background:#eef3f6;color:#122538;font:17px/1.55 system-ui,sans-serif}}
body {{max-width:65rem;margin:0 auto;padding:clamp(1rem,5vw,4rem)}}
h1 {{font:600 clamp(2rem,7vw,3.8rem)/1.08 Georgia,serif;margin:0 0 .4em}}
p {{max-width:42rem}}
small {{display:block;color:#384f63;font-weight:400}}
.table {{overflow-x:auto;background:#fff;border-top:4px solid #126455}}
table {{border-collapse:collapse;width:100%;text-align:left}}
td,th {{padding:.85rem 1rem;border-bottom:1px solid #c2ced8}}
thead {{background:#deebe7}}
td {{white-space:nowrap;font-variant-numeric:tabular-nums}}
a {{color:#075749}}
a:focus-visible {{outline:3px solid #126455;outline-offset:3px}}
</style>
<main><h1>Live CAPTCHA benchmark</h1>
<p><strong>{successful}/{total}</strong> URLs returned HTTP 2xx. {summary["manual_trials"]} manual
trials recorded.</p>
<p>HTTP timing measures the final response headers. Open each demo to observe its
interactive behavior. All submissions and timings for manual trials are recorded by the operator.</p>
<p><small>Checked {escape(timestamp)}</small></p>
<div class="table"><table>
<thead><tr><th scope="col">Website</th><th scope="col">HTTP</th>
<th scope="col">Time to headers</th><th scope="col">Manual verification</th></tr></thead>
<tbody>{"".join(items)}</tbody></table></div></main></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--manual-results", type=Path, metavar="CSV")
    parser.add_argument("--output", type=Path, default=Path("runs/live_benchmark"))
    parser.add_argument("--timeout", type=float, default=10)
    args = parser.parse_args()
    if not 0 < args.timeout < float("inf"):
        parser.error("--timeout must be positive and finite")
    try:
        sites = load_sites(args.manifest)
        manual = load_manual_results(args.manual_results, sites)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for site in sites:
        row = probe(site, args.timeout)
        row["manual_trials"] = manual.get(site["name"], [])
        rows.append(row)
        print(f'{row["name"]}: {row["http_status"] or row["error"]}', flush=True)
    summary = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(
        json.dumps({"checked_at": timestamp, "summary": summary, "sites": rows}, indent=2),
        encoding="utf-8",
    )
    report = args.output / "index.html"
    report.write_text(render_report(rows, summary, timestamp), encoding="utf-8")
    print(report.resolve())


if __name__ == "__main__":
    main()

