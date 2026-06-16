"""
Research paper crawler for cat behavior agent.
Sources: ArXiv cs.SD + cs.CV + cs.LG + Semantic Scholar.
Deduplication via SHA256. Appends to SECOND-KNOWLEDGE-BRAIN.md.
Schedule: weekly Sunday 02:00 via APScheduler.
"""
from __future__ import annotations

import logging
import os
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional

logger = logging.getLogger(__name__)

BRAIN_PATH = os.path.join(os.path.dirname(__file__), "..", "SECOND-KNOWLEDGE-BRAIN.md")

ARXIV_QUERIES = [
    "cat vocalization classification deep learning",
    "feline audio behavior recognition",
    "animal sound classification transformer",
    "bioacoustics machine learning neural network",
    "domestic cat meow purr acoustic analysis",
]

S2_QUERIES = [
    "cat vocalization behavior recognition",
    "feline bioacoustics machine learning",
    "animal audio classification neural network",
    "purr analysis frequency domestic cat",
    "meow acoustic features classification",
]

DOMAIN_KEYWORDS = [
    "cat", "feline", "meow", "purr", "trill", "hiss", "vocalization",
    "bioacoustics", "animal sound", "wav2vec", "mfcc", "audio classification",
    "behavior recognition", "f0", "formant", "spectral", "soundscape",
]

ARXIV_CATEGORIES = ["cs.SD", "cs.CV", "cs.LG"]


@dataclass
class PaperEntry:
    title: str
    authors: str
    year: str
    venue: str
    doi: str
    abstract: str
    key_finding: str = ""
    relevance: str = ""


class KnowledgeUpdater:
    def __init__(self, memory_manager=None, brain_path: str = BRAIN_PATH):
        self._memory = memory_manager
        self.brain_path = brain_path

    def run_update(self) -> int:
        logger.info("Starting knowledge update...")
        papers: List[PaperEntry] = []
        for q in ARXIV_QUERIES:
            try:
                papers.extend(self._crawl_arxiv(q))
            except Exception as e:
                logger.warning("ArXiv crawl error [%s]: %s", q, e)
        for q in S2_QUERIES:
            try:
                papers.extend(self._crawl_semantic_scholar(q))
            except Exception as e:
                logger.warning("S2 crawl error [%s]: %s", q, e)

        papers = self._deduplicate(papers)
        papers = self._score_and_filter(papers)
        n_new = 0
        for paper in papers[:20]:
            if not self._is_known(paper):
                self._append_to_brain(paper)
                self._mark_known(paper)
                n_new += 1
        self._log_update(n_new)
        logger.info("Knowledge update complete: %d new papers", n_new)
        return n_new

    def _crawl_arxiv(self, query: str, max_results: int = 30) -> List[PaperEntry]:
        base = "http://export.arxiv.org/api/query"
        cats = "+OR+".join(f"cat:{c}" for c in ARXIV_CATEGORIES)
        full_query = f"({urllib.parse.quote(query)})+AND+({cats})"
        url = f"{base}?search_query={full_query}&max_results={max_results}&sortBy=submittedDate&sortOrder=descending"
        req = urllib.request.Request(url, headers={"User-Agent": "cat-behavior-agent/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()
        return self._parse_arxiv_xml(content)

    def _parse_arxiv_xml(self, content: bytes) -> List[PaperEntry]:
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(content)
        papers = []
        for entry in root.findall("atom:entry", ns):
            title_el = entry.find("atom:title", ns)
            summary_el = entry.find("atom:summary", ns)
            published_el = entry.find("atom:published", ns)
            authors = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns) if a.find("atom:name", ns) is not None]
            id_el = entry.find("atom:id", ns)
            title = (title_el.text or "").strip().replace("\n", " ")
            abstract = (summary_el.text or "").strip().replace("\n", " ")
            year = (published_el.text or "")[:4] if published_el is not None else ""
            doi = (id_el.text or "").replace("http://arxiv.org/abs/", "arxiv:")
            papers.append(PaperEntry(
                title=title,
                authors=", ".join(authors[:3]),
                year=year,
                venue="ArXiv",
                doi=doi,
                abstract=abstract,
                key_finding=abstract[:200],
                relevance="ArXiv preprint",
            ))
        return papers

    def _crawl_semantic_scholar(self, query: str, limit: int = 20) -> List[PaperEntry]:
        url = (
            f"https://api.semanticscholar.org/graph/v1/paper/search"
            f"?query={urllib.parse.quote(query)}&limit={limit}"
            f"&fields=title,authors,year,venue,externalIds,abstract"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "cat-behavior-agent/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            import json
            data = json.loads(resp.read())
        papers = []
        for item in data.get("data", []):
            authors = [a.get("name", "") for a in item.get("authors", [])[:3]]
            ext = item.get("externalIds", {})
            doi = ext.get("DOI", "") or ext.get("ArXiv", "")
            abstract = (item.get("abstract") or "")[:500]
            papers.append(PaperEntry(
                title=item.get("title", ""),
                authors=", ".join(authors),
                year=str(item.get("year", "")),
                venue=item.get("venue", "Semantic Scholar"),
                doi=doi,
                abstract=abstract,
                key_finding=abstract[:200],
                relevance="Semantic Scholar",
            ))
        return papers

    def _deduplicate(self, papers: List[PaperEntry]) -> List[PaperEntry]:
        import hashlib
        seen = set()
        unique = []
        for p in papers:
            h = hashlib.sha256(f"{p.title}{p.doi}".encode()).hexdigest()
            if h not in seen:
                seen.add(h)
                unique.append(p)
        return unique

    def _score_and_filter(self, papers: List[PaperEntry]) -> List[PaperEntry]:
        now = datetime.utcnow()
        scored = []
        for p in papers:
            recency = 0.0
            try:
                year = int(p.year[:4])
                age_days = (now - datetime(year, 1, 1)).days
                recency = max(0.0, 1.0 - age_days / 365.0)
            except Exception as e:
                logger.debug("Recency parse failed for %s: %s", p.title, e)
            text = f"{p.title} {p.abstract}".lower()
            matches = sum(1 for kw in DOMAIN_KEYWORDS if kw in text)
            relevance = min(matches / max(len(DOMAIN_KEYWORDS), 1), 1.0)
            score = 0.6 * recency + 0.4 * relevance
            scored.append((score, p))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in scored if _ > 0.05]

    def _is_known(self, paper: PaperEntry) -> bool:
        if self._memory:
            return self._memory.is_known_paper(paper.title, paper.doi)
        return False

    def _mark_known(self, paper: PaperEntry) -> None:
        if self._memory:
            self._memory.mark_paper_known(paper.title, paper.doi)

    def _append_to_brain(self, paper: PaperEntry) -> None:
        key_finding = paper.key_finding[:150].replace("|", "/")
        row = f"| {paper.title[:60]} | {paper.authors[:40]} | {paper.year} | {paper.venue[:20]} | {paper.doi[:40]} | {key_finding} | Auto-crawled |\n"
        try:
            with open(self.brain_path, "r", encoding="utf-8") as f:
                content = f.read()
            marker = "## Key Research Papers"
            table_end = "## State-of-the-Art Models"
            if marker in content and table_end in content:
                insert_pos = content.index(table_end) - 1
                content = content[:insert_pos] + row + content[insert_pos:]
            else:
                content += f"\n{row}"
            with open(self.brain_path, "w", encoding="utf-8") as f:
                f.write(content)
        except Exception as e:
            logger.warning("Brain append error: %s", e)

    def _log_update(self, n_new: int) -> None:
        try:
            with open(self.brain_path, "r", encoding="utf-8") as f:
                content = f.read()
            log_marker = "## Knowledge Update Log"
            entry = f"| {datetime.utcnow().date().isoformat()} | {n_new} | ArXiv + Semantic Scholar | Weekly scheduled run |\n"
            if log_marker in content:
                idx = content.index(log_marker) + len(log_marker)
                next_line = content.find("\n", idx) + 1
                table_header_end = content.find("\n", content.find("|---", next_line)) + 1
                content = content[:table_header_end] + entry + content[table_header_end:]
            with open(self.brain_path, "w", encoding="utf-8") as f:
                f.write(content)
        except Exception as e:
            logger.debug("Log update error: %s", e)

    def start_scheduler(self) -> None:
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            from apscheduler.triggers.cron import CronTrigger
            scheduler = BackgroundScheduler()
            scheduler.add_job(self.run_update, CronTrigger(day_of_week="sun", hour=2, minute=0))
            scheduler.start()
            logger.info("Knowledge updater scheduled: weekly Sunday 02:00")
        except Exception as e:
            logger.warning("Scheduler start failed: %s", e)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    updater = KnowledgeUpdater()
    n = updater.run_update()
    print(f"Added {n} new papers to SECOND-KNOWLEDGE-BRAIN.md")
