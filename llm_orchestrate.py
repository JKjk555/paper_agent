import os
import re
import sys
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek

from mcp_client import create_mcp_client
from schemas import PDFReaderOutput, PaperSearchOutput

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("paper_agent_orchestrate")

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8000")
SYSTEM_PROMPT_FILE = BASE_DIR / "system_prompt.txt"

MAX_TOOL_CALLS_PER_ROUND = 15
MAX_PDF_TEXT_CHARS = 40000


def _load_system_prompt() -> str:
    if SYSTEM_PROMPT_FILE.exists():
        try:
            return SYSTEM_PROMPT_FILE.read_text(encoding="utf-8").strip()
        except Exception as e:
            logger.warning(f"读取 system_prompt.txt 失败: {e}")
    return _default_system_prompt()


def _default_system_prompt() -> str:
    return (
        "你是专业学术论文分析助手。严格按流程执行：\n"
        "Step1: 需要本地PDF内容则调用 pdf_reader；\n"
        "Step2: 需要学术联网数据则调用 paper_search；\n"
        "Step3: 整合本地PDF + 联网检索结果，缺一不可；\n"
        "Step4: 结构化输出：核心观点、研究局限、最新相关研究、参考文献整理；\n"
        "Step5: 工具失败时清晰告知故障与解决方案。\n"
        "禁止编造任何论文数据、引用、结论，所有内容标注来源。"
    )


@dataclass
class AgentContext:
    pdf_content: Optional[PDFReaderOutput] = None
    search_history: list[PaperSearchOutput] = field(default_factory=list)
    pdf_text_truncated: bool = False
    last_pdf_path: Optional[str] = None


class PaperAgent:
    def __init__(self):
        if not DEEPSEEK_API_KEY:
            raise RuntimeError(
                "未配置 DEEPSEEK_API_KEY，请在 .env 中设置该环境变量。"
            )
        self.llm = ChatDeepSeek(
            model=DEEPSEEK_MODEL,
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
            temperature=0.1,
        )
        self.mcp = create_mcp_client(base_url=MCP_SERVER_URL)
        self.system_prompt = _load_system_prompt()
        self.tools = [self._make_pdf_reader_tool(), self._make_paper_search_tool()]
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        self.context = AgentContext()

    @staticmethod
    def _normalize_dsml_tags(content: str) -> str:
        if not content:
            return content
        c = content
        c = re.sub(r"<\|\s*\/\s*\|\s*DSML\s*\|\s*", "<|/DSML|", c, flags=re.IGNORECASE)
        c = re.sub(r"<\|\s*\|\s*DSML\s*\|\s*", "<|DSML|", c, flags=re.IGNORECASE)
        c = re.sub(r"(<\|\/?DSML\|[^|>]*?)>", r"\1|>", c, flags=re.IGNORECASE)
        return c

    @staticmethod
    def _has_dsml_tag(content: str) -> bool:
        if not content:
            return False
        if "<|DSML|" in content or "<|/DSML|" in content:
            return True
        if "DSML" in content and "<|" in content:
            return bool(re.search(r"<\|\s*(?:\/\s*\|\s*)?\S*DSML", content, re.IGNORECASE))
        return False

    @staticmethod
    def _parse_dsml_tool_calls(content: str) -> tuple[list, str]:
        if not content or not PaperAgent._has_dsml_tag(content):
            return [], content
        normalized = PaperAgent._normalize_dsml_tags(content)
        dsml_tool_calls_re = re.compile(
            r"<\|DSML\|tool_calls\|(.*?)<\|\/DSML\|tool_calls\|>",
            re.IGNORECASE | re.DOTALL,
        )
        block_match = dsml_tool_calls_re.search(normalized)
        if not block_match:
            cleaned = re.sub(r"<\|\/?DSML\|[^|]*\|>", "", content, flags=re.IGNORECASE | re.DOTALL)
            cleaned = re.sub(r"<\|\s*(?:\/\s*\|\s*)?[^>]*DSML[^>]*>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
            return [], cleaned.strip()
        block = block_match.group(1)
        invoke_re = re.compile(
            r"<\|DSML\|invoke\s+name=\"([^\"]+)\"\s*\|(.*?)<\|\/DSML\|invoke\|>",
            re.IGNORECASE | re.DOTALL,
        )
        param_re = re.compile(
            r"<\|DSML\|parameter\s+name=\"([^\"]+)\""
            r"(?:\s+string=\"(?P<is_str>true|false)\")?"
            r"\s*\|(.*?)(?=<\|\/DSML\|parameter\|>)",
            re.IGNORECASE | re.DOTALL,
        )
        import uuid as _uuid
        calls: list = []
        for invoke_match in invoke_re.finditer(block):
            tool_name = invoke_match.group(1).strip()
            invoke_body = invoke_match.group(2)
            args: dict[str, Any] = {}
            for pm in param_re.finditer(invoke_body):
                p_name = pm.group(1).strip()
                is_str = (pm.group("is_str") or "true").lower() == "true"
                raw_val = pm.group(3).strip()
                raw_val = raw_val.rstrip("|").strip()
                if not is_str:
                    if raw_val.lower() in {"true", "false"}:
                        args[p_name] = raw_val.lower() == "true"
                    else:
                        try:
                            if "." in raw_val:
                                args[p_name] = float(raw_val)
                            else:
                                args[p_name] = int(raw_val)
                        except ValueError:
                            args[p_name] = raw_val
                else:
                    args[p_name] = raw_val
            if tool_name:
                calls.append(
                    {
                        "name": tool_name,
                        "args": args,
                        "id": f"dsml_{_uuid.uuid4().hex[:10]}",
                    }
                )
        cleaned_head = content[: block_match.start()]
        cleaned_tail = content[block_match.end() :]
        cleaned = (cleaned_head + cleaned_tail).strip()
        cleaned = re.sub(r"<\|\/?DSML\|[^|]*\|>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"<\|\s*(?:\/\s*\|\s*)?[^>]*DSML[^>]*>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        cleaned = cleaned.strip()
        if calls and not cleaned:
            cleaned = f"[Agent 解析到需要调用的工具：{', '.join(c['name'] for c in calls)}]"
        return calls, cleaned

    def _make_pdf_reader_tool(self):
        @tool
        def pdf_reader(file_path: str) -> str:
            """读取本地PDF文件，提取全文文本与元信息。
            仅当用户提供本地PDF文件路径时调用。
            参数：file_path 为PDF文件的绝对路径。"""
            return self._run_pdf_reader(file_path)
        return pdf_reader

    def _make_paper_search_tool(self):
        @tool
        def paper_search(
            query: str,
            max_results: int = 10,
            year_from: Optional[int] = None,
            year_to: Optional[int] = None,
        ) -> str:
            """学术联网检索工具，从Semantic Scholar和CrossRef检索论文。
            必须调用的场景：用户询问论文引用/作者研究/领域进展、需要对比文献或相似论文、
            PDF中的DOI/标题需要补充外部信息。"""
            return self._run_paper_search(query, max_results, year_from, year_to)
        return paper_search

    def _run_pdf_reader(self, file_path: str) -> str:
        try:
            result = self.mcp.pdf_reader(file_path)
        except Exception as e:
            logger.exception(f"调用MCP pdf_reader失败: {e}")
            return json.dumps(
                {
                    "success": False,
                    "error_message": f"MCP连接失败: {str(e)}，请确认MCP服务已启动 ({MCP_SERVER_URL})",
                },
                ensure_ascii=False,
            )

        if result.success:
            self.context.pdf_content = result
            self.context.last_pdf_path = file_path
            full_text = result.full_text or ""
            if len(full_text) > MAX_PDF_TEXT_CHARS:
                truncated = full_text[:MAX_PDF_TEXT_CHARS]
                self.context.pdf_text_truncated = True
                result.full_text = truncated
                logger.info(f"PDF文本过长，已截断至 {MAX_PDF_TEXT_CHARS} 字符")
            return result.model_dump_json(ensure_ascii=False, indent=2)
        else:
            return result.model_dump_json(ensure_ascii=False, indent=2)

    def _run_paper_search(
        self,
        query: str,
        max_results: int = 10,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
    ) -> str:
        try:
            result = self.mcp.paper_search(query, max_results, year_from, year_to)
        except Exception as e:
            logger.exception(f"调用MCP paper_search失败: {e}")
            return json.dumps(
                {
                    "success": False,
                    "error_message": f"MCP连接失败: {str(e)}，请确认MCP服务已启动 ({MCP_SERVER_URL})",
                },
                ensure_ascii=False,
            )
        if result.success:
            self.context.search_history.append(result)
        return result.model_dump_json(ensure_ascii=False, indent=2)

    def _needs_auto_pdf(self, user_input: str) -> Optional[str]:
        m = re.search(
            r"([A-Za-z]:\\[^\s\"']+\.pdf|/[^\s\"']+\.pdf)",
            user_input,
            flags=re.IGNORECASE,
        )
        if m:
            return m.group(1)
        return None

    def _has_pdf_context(self) -> bool:
        return self.context.pdf_content is not None and self.context.pdf_content.success

    def _has_search_context(self) -> bool:
        return any(s.success and s.results for s in self.context.search_history)

    def run(self, user_input: str) -> str:
        messages: list = [SystemMessage(content=self.system_prompt)]

        auto_pdf = self._needs_auto_pdf(user_input)
        initial_tools_log: list[str] = []
        if auto_pdf and not self._has_pdf_context():
            logger.info(f"自动识别到PDF路径: {auto_pdf}")
            initial_tools_log.append(f"[Step1] 检测到PDF路径，自动调用 pdf_reader ...")
            pdf_result = self._run_pdf_reader(auto_pdf)
            try:
                parsed = json.loads(pdf_result)
                if parsed.get("success"):
                    initial_tools_log.append(
                        f"  ✓ PDF读取成功：{parsed.get('total_pages',0)}页，"
                        f"文本长度 {len(parsed.get('full_text',''))} 字符"
                    )
                else:
                    initial_tools_log.append(f"  ✗ PDF读取失败：{parsed.get('error_message','未知错误')}")
            except Exception:
                initial_tools_log.append("  ✗ PDF读取结果解析失败")

        messages.append(HumanMessage(content=user_input))

        round_idx = 0
        while round_idx < MAX_TOOL_CALLS_PER_ROUND:
            round_idx += 1
            try:
                ai_msg = self.llm_with_tools.invoke(messages)
            except Exception as e:
                logger.exception(f"LLM调用失败: {e}")
                return f"\n".join(initial_tools_log) + f"\n[错误] LLM调用失败: {e}"

            if not isinstance(ai_msg, AIMessage):
                break

            combined_tool_calls: list = list(ai_msg.tool_calls or [])
            ai_content = ai_msg.content if isinstance(ai_msg.content, str) else ""
            if not combined_tool_calls and PaperAgent._has_dsml_tag(ai_content):
                dsml_calls, cleaned = PaperAgent._parse_dsml_tool_calls(ai_content)
                if dsml_calls:
                    logger.info(f"从DSML标签解析到 {len(dsml_calls)} 个工具调用")
                    combined_tool_calls.extend(dsml_calls)
                    try:
                        ai_msg.content = cleaned
                    except Exception:
                        pass

            messages.append(ai_msg)

            if not combined_tool_calls:
                break

            for tc in combined_tool_calls:
                if isinstance(tc, dict):
                    tool_name = tc.get("name")
                    tool_args = tc.get("args") or {}
                    tool_call_id = tc.get("id") or ""
                else:
                    tool_name = getattr(tc, "name", "")
                    tool_args = getattr(tc, "args", None) or {}
                    tool_call_id = getattr(tc, "id", "") or ""
                initial_tools_log.append(f"[工具调用#{round_idx}] {tool_name}({tool_args})")
                logger.info(f"工具调用: {tool_name} args={tool_args}")

                if tool_name == "pdf_reader":
                    content = self._run_pdf_reader(tool_args.get("file_path", ""))
                elif tool_name == "paper_search":
                    content = self._run_paper_search(
                        query=tool_args.get("query", ""),
                        max_results=tool_args.get("max_results", 10),
                        year_from=tool_args.get("year_from"),
                        year_to=tool_args.get("year_to"),
                    )
                else:
                    content = json.dumps(
                        {"success": False, "error_message": f"未知工具: {tool_name}"},
                        ensure_ascii=False,
                    )
                messages.append(
                    ToolMessage(content=content, tool_call_id=tool_call_id)
                )

        try:
            final_msg = self.llm.invoke(messages)
            answer = final_msg.content if final_msg and final_msg.content else ""
        except Exception as e:
            logger.exception(f"生成最终答案失败: {e}")
            answer = f"[错误] 生成最终答案失败: {e}"

        warnings = []
        if self._has_pdf_context() and not self._has_search_context():
            warnings.append(
                "⚠  提示：当前分析仅基于本地PDF文本，未执行学术联网检索。"
                "如需补充最新研究、引用数据或对比文献，请在提问中明确要求检索。"
            )
        if self.context.pdf_text_truncated:
            warnings.append(
                "⚠  提示：PDF全文过长，分析仅基于前部分截断文本。"
                "如需完整分析建议拆分PDF或增加截断长度。"
            )

        log_block = "\n".join(initial_tools_log)
        if warnings:
            log_block += "\n" + "\n".join(warnings)

        if log_block:
            return log_block + "\n\n" + str(answer)
        return str(answer)


def interactive():
    print("=" * 60)
    print(" PaperAgent 学术论文分析助手")
    print(" 输入问题开始分析，输入 exit 退出")
    print("=" * 60)
    try:
        agent = PaperAgent()
    except Exception as e:
        print(f"初始化失败: {e}")
        sys.exit(1)

    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("再见。")
            break
        print()
        answer = agent.run(user_input)
        print(answer)


def _setup_console_encoding() -> None:
    import os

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
    _setup_console_encoding()

    if len(sys.argv) > 1:
        agent = PaperAgent()
        combined = " ".join(sys.argv[1:])
        print(agent.run(combined))
    else:
        interactive()
