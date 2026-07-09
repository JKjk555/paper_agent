import json
import logging
import re
from typing import Any, Optional

import requests
from pydantic import BaseModel, Field

from schemas import (
    PDFReaderOutput,
    PaperSearchOutput,
)

logger = logging.getLogger("paper_agent_client")

_SSE_DATA_RE = re.compile(r"data:\s*(.+)", re.IGNORECASE)


class MCPClientConfig(BaseModel):
    base_url: str = Field(
        "http://127.0.0.1:8000", description="MCP Server 基础地址（不含 /mcp）"
    )
    timeout: int = Field(90, description="请求总超时时间（秒），检索需联网建议至少 60s")


def _base_url_to_mcp_path(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.endswith("/mcp"):
        return base_url
    return base_url + "/mcp"


def _parse_sse_json(text: str) -> dict:
    if not text:
        raise ValueError("响应为空")
    m = _SSE_DATA_RE.search(text)
    if m:
        payload = m.group(1).strip()
    else:
        payload = text.strip()
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        if payload.startswith("{") or payload.startswith("["):
            raise
        raise ValueError(
            f"响应不是合法JSON，前300字符: {payload[:300]}"
        )


class MCPClient:
    def __init__(self, config: MCPClientConfig):
        self.config = config
        self._endpoint = _base_url_to_mcp_path(config.base_url)
        self._session = requests.Session()
        self._session_id: Optional[str] = None
        self._initialized = False
        self._req_id = 0

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _ensure_initialized(self) -> None:
        if self._initialized and self._session_id:
            return
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "paper-agent-client", "version": "1.0.0"},
            },
        }
        resp_text, session_id = self._http_post(payload, with_session=False)
        self._session_id = session_id
        self._initialized = True
        if not session_id:
            logger.warning("initialize 未返回 mcp-session-id，后续调用可能失败")

    def _http_post(self, payload: dict, with_session: bool = True) -> tuple[str, Optional[str]]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if with_session and self._session_id:
            headers["mcp-session-id"] = self._session_id
        try:
            resp = self._session.post(
                self._endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                timeout=self.config.timeout,
            )
        except requests.RequestException as e:
            raise RuntimeError(
                f"请求 MCP Server 失败: {e}。请确认 MCP Server 是否启动 "
                f"(endpoint={self._endpoint})"
            ) from e
        if resp.status_code >= 400:
            raise RuntimeError(
                f"MCP Server 返回 HTTP {resp.status_code}: {resp.text[:500]}"
            )
        sid = resp.headers.get("mcp-session-id")
        return resp.text, sid

    def _rpc(self, method: str, params: Optional[dict] = None) -> Any:
        self._ensure_initialized()
        payload = {"jsonrpc": "2.0", "id": self._next_id(), "method": method}
        if params is not None:
            payload["params"] = params
        resp_text, _sid = self._http_post(payload, with_session=True)
        rpc = _parse_sse_json(resp_text)
        if "error" in rpc:
            err = rpc["error"]
            raise RuntimeError(
                f"MCP 调用 {method} 失败: code={err.get('code')} "
                f"message={err.get('message')} data={err.get('data')}"
            )
        return rpc.get("result")

    @staticmethod
    def _content_to_text(result: Any) -> str:
        if result is None:
            return ""
        if isinstance(result, str):
            return result
        if isinstance(result, dict) and "content" in result:
            content = result["content"]
        else:
            content = result
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(item.get("text") or item.get("content") or "")
                elif hasattr(item, "text"):
                    parts.append(getattr(item, "text"))
                else:
                    parts.append(str(item))
            return "\n".join(p for p in parts if p)
        if isinstance(content, dict):
            return content.get("text") or content.get("content") or json.dumps(
                content, ensure_ascii=False
            )
        return str(content)

    def list_tools(self) -> list:
        result = self._rpc("tools/list")
        tools = result.get("tools", []) if isinstance(result, dict) else []
        out = []
        for t in tools:
            if isinstance(t, dict):
                out.append(
                    {
                        "name": t.get("name"),
                        "description": t.get("description"),
                        "inputSchema": t.get("inputSchema"),
                    }
                )
            else:
                out.append(
                    {
                        "name": getattr(t, "name", None),
                        "description": getattr(t, "description", None),
                    }
                )
        return out

    def call_tool(self, tool_name: str, arguments: dict) -> str:
        result = self._rpc(
            "tools/call", {"name": tool_name, "arguments": arguments}
        )
        return self._content_to_text(result)

    def pdf_reader(self, file_path: str) -> PDFReaderOutput:
        raw_text = self.call_tool("pdf_reader", {"file_path": file_path})
        if not raw_text:
            return PDFReaderOutput(
                success=False,
                file_path=file_path,
                total_pages=0,
                error_message="工具返回空内容",
            )
        try:
            data = json.loads(raw_text)
        except Exception as e:
            return PDFReaderOutput(
                success=False,
                file_path=file_path,
                total_pages=0,
                error_message=f"解析工具返回JSON失败: {e} | raw={raw_text[:300]}",
            )
        return PDFReaderOutput.model_validate(data)

    def paper_search(
        self,
        query: str,
        max_results: int = 10,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
    ) -> PaperSearchOutput:
        args: dict[str, Any] = {
            "query": query,
            "max_results": max_results,
        }
        if year_from is not None:
            args["year_from"] = year_from
        if year_to is not None:
            args["year_to"] = year_to
        raw_text = self.call_tool("paper_search", args)
        if not raw_text:
            return PaperSearchOutput(
                success=False,
                query=query,
                total_hits=0,
                error_message="工具返回空内容",
            )
        try:
            data = json.loads(raw_text)
        except Exception as e:
            return PaperSearchOutput(
                success=False,
                query=query,
                total_hits=0,
                error_message=f"解析工具返回JSON失败: {e} | raw={raw_text[:300]}",
            )
        return PaperSearchOutput.model_validate(data)


def create_mcp_client(
    base_url: str = "http://127.0.0.1:8000", timeout: int = 90
) -> MCPClient:
    config = MCPClientConfig(base_url=base_url, timeout=timeout)
    return MCPClient(config=config)


def _setup_console_encoding() -> None:
    import os
    import sys

    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if os.name == "nt":
        try:
            os.system("chcp 65001 >nul 2>&1")
        except Exception:
            pass
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


if __name__ == "__main__":
    import argparse
    import sys

    _setup_console_encoding()

    parser = argparse.ArgumentParser(description="PaperAgent MCP Client 测试工具")
    parser.add_argument(
        "--url", default="http://127.0.0.1:8000", help="MCP Server 基础地址（不含 /mcp）"
    )
    parser.add_argument("--timeout", type=int, default=90, help="请求超时时间（秒）")
    parser.add_argument("--list-tools", action="store_true", help="列出可用工具")
    parser.add_argument("--pdf", help="指定PDF路径进行读取测试")
    parser.add_argument("--search", help="指定关键词进行检索测试")
    parser.add_argument("--max-results", type=int, default=5, help="检索结果数量")
    args = parser.parse_args()

    client = create_mcp_client(base_url=args.url, timeout=args.timeout)

    if args.list_tools:
        try:
            tools = client.list_tools()
            print(f"可用工具（共 {len(tools)} 个）:")
            for t in tools:
                name = t.get("name")
                desc = (t.get("description") or "").strip().splitlines()[0]
                print(f"  - {name}: {desc}")
        except Exception as e:
            print(f"获取工具列表失败: {e}")

    if args.pdf:
        try:
            result = client.pdf_reader(args.pdf)
            print("PDF读取结果:")
            print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
        except Exception as e:
            print(f"PDF读取失败: {e}")

    if args.search:
        try:
            result = client.paper_search(args.search, max_results=args.max_results)
            print("检索结果:")
            print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
        except Exception as e:
            print(f"检索失败: {e}")
