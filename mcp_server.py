import os
import sys
import json
import logging
from typing import Any

from mcp.server.fastmcp import FastMCP
from pypdf import PdfReader
import requests

from schemas import (
    PDFReaderInput,
    PDFReaderOutput,
    PDFPageContent,
    PaperSearchInput,
    PaperSearchOutput,
    PaperSearchResult,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("paper_agent_mcp")

mcp = FastMCP("PaperAgentMCP", host="127.0.0.1", port=8000)

SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper/search"
CROSSREF_API = "https://api.crossref.org/works"

DEFAULT_SEMANTIC_SCHOLAR_FIELDS = (
    "title,authors,year,venue,externalIds,abstract,url,citationCount"
)


def _read_pdf(file_path: str) -> PDFReaderOutput:
    if not os.path.exists(file_path):
        return PDFReaderOutput(
            success=False,
            file_path=file_path,
            total_pages=0,
            error_message=f"文件不存在: {file_path}",
        )

    if not file_path.lower().endswith(".pdf"):
        return PDFReaderOutput(
            success=False,
            file_path=file_path,
            total_pages=0,
            error_message=f"文件不是PDF格式: {file_path}",
        )

    try:
        reader = PdfReader(file_path)
        total_pages = len(reader.pages)

        pages: list[PDFPageContent] = []
        full_text_parts: list[str] = []

        for i, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as e:
                logger.warning(f"提取第{i}页文本失败: {e}")
                text = ""
            pages.append(PDFPageContent(page_num=i, text=text))
            full_text_parts.append(text)

        metadata = reader.metadata or {}
        title = metadata.get("/Title")
        author = metadata.get("/Author")

        full_text = "\n\n".join(full_text_parts)

        return PDFReaderOutput(
            success=True,
            file_path=file_path,
            total_pages=total_pages,
            title=title,
            author=author,
            pages=pages,
            full_text=full_text,
        )

    except Exception as e:
        logger.exception(f"读取PDF失败: {e}")
        return PDFReaderOutput(
            success=False,
            file_path=file_path,
            total_pages=0,
            error_message=f"读取PDF失败: {str(e)}",
        )


def _search_semantic_scholar(
    query: str, max_results: int, year_from: int | None, year_to: int | None
) -> tuple[list[PaperSearchResult], int]:
    params: dict[str, Any] = {
        "query": query,
        "limit": max_results,
        "fields": DEFAULT_SEMANTIC_SCHOLAR_FIELDS,
    }
    if year_from is not None or year_to is not None:
        yf = year_from or 1900
        yt = year_to or 2100
        params["year"] = f"{yf}-{yt}"

    try:
        resp = requests.get(SEMANTIC_SCHOLAR_API, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.warning(f"Semantic Scholar检索失败: {e}")
        return [], 0

    total = data.get("total", 0)
    results = []
    for item in data.get("data", []):
        authors = [
            a.get("name", "") for a in item.get("authors", []) if a.get("name")
        ]
        doi = (item.get("externalIds") or {}).get("DOI")
        results.append(
            PaperSearchResult(
                title=item.get("title", "") or "",
                authors=authors,
                year=item.get("year"),
                venue=item.get("venue"),
                doi=doi,
                abstract=item.get("abstract"),
                url=item.get("url"),
                citations=item.get("citationCount"),
            )
        )
    return results, total


def _search_crossref(
    query: str, max_results: int, year_from: int | None, year_to: int | None
) -> tuple[list[PaperSearchResult], int]:
    params: dict[str, Any] = {
        "query": query,
        "rows": max_results,
        "select": "title,author,issued,container-title,DOI,abstract,URL,is-referenced-by-count",
    }
    if year_from is not None:
        params["filter"] = f"from-pub-date:{year_from}-01-01"
    if year_to is not None:
        filter_val = params.get("filter", "")
        if filter_val:
            filter_val += ","
        filter_val += f"until-pub-date:{year_to}-12-31"
        params["filter"] = filter_val

    try:
        resp = requests.get(CROSSREF_API, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.warning(f"CrossRef检索失败: {e}")
        return [], 0

    message = data.get("message", {})
    total = message.get("total-results", 0)
    results = []
    for item in message.get("items", []):
        title_list = item.get("title", [])
        title = title_list[0] if title_list else ""
        authors = [
            f"{a.get('given','')} {a.get('family','')}".strip()
            for a in item.get("author", [])
        ]
        authors = [a for a in authors if a]
        issued_parts = (item.get("issued") or {}).get("date-parts", [[]])
        year = issued_parts[0][0] if issued_parts and issued_parts[0] else None
        venues = item.get("container-title", [])
        venue = venues[0] if venues else None
        abstract = item.get("abstract")
        if abstract and abstract.startswith("<jats:abstract>"):
            import re
            abstract = re.sub(r"<[^>]+>", "", abstract).strip()

        results.append(
            PaperSearchResult(
                title=title,
                authors=authors,
                year=year,
                venue=venue,
                doi=item.get("DOI"),
                abstract=abstract,
                url=item.get("URL"),
                citations=item.get("is-referenced-by-count"),
            )
        )
    return results, total


def _search_papers(
    query: str, max_results: int, year_from: int | None, year_to: int | None
) -> PaperSearchOutput:
    if not query or not query.strip():
        return PaperSearchOutput(
            success=False,
            query=query,
            total_hits=0,
            error_message="检索关键词不能为空",
        )

    results, total = _search_semantic_scholar(
        query, max_results, year_from, year_to
    )

    if not results:
        logger.info("Semantic Scholar无结果，尝试CrossRef")
        results, total = _search_crossref(
            query, max_results, year_from, year_to
        )

    return PaperSearchOutput(
        success=True,
        query=query,
        total_hits=total,
        results=results,
    )


@mcp.tool()
def pdf_reader(file_path: str) -> str:
    """读取本地PDF文件，提取全文文本、元信息（标题/作者/页码）。
    入参：file_path 为PDF文件的绝对路径。"""
    input_data = PDFReaderInput(file_path=file_path)
    output = _read_pdf(input_data.file_path)
    return json.dumps(output.model_dump(), ensure_ascii=False, indent=2)


@mcp.tool()
def paper_search(
    query: str,
    max_results: int = 10,
    year_from: int | None = None,
    year_to: int | None = None,
) -> str:
    """学术联网检索工具，基于Semantic Scholar与CrossRef，支持按关键词/DOI/作者检索论文。
    入参：query 检索词；max_results 返回数量(1-50)；year_from/year_to 可选年份过滤。"""
    input_data = PaperSearchInput(
        query=query,
        max_results=max_results,
        year_from=year_from,
        year_to=year_to,
    )
    output = _search_papers(
        input_data.query,
        input_data.max_results,
        input_data.year_from,
        input_data.year_to,
    )
    return json.dumps(output.model_dump(), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    logger.info("启动 PaperAgent MCP Server on 127.0.0.1:8000 (transport=streamable-http) ...")
    mcp.run(transport="streamable-http")
