from pydantic import BaseModel, Field
from typing import List, Optional


class PDFReaderInput(BaseModel):
    file_path: str = Field(..., description="本地PDF文件的绝对路径")


class PDFPageContent(BaseModel):
    page_num: int = Field(..., description="页码，从1开始")
    text: str = Field(..., description="该页提取的文本内容")


class PDFReaderOutput(BaseModel):
    success: bool = Field(..., description="是否成功读取PDF")
    file_path: str = Field(..., description="PDF文件路径")
    total_pages: int = Field(..., description="PDF总页数")
    title: Optional[str] = Field(None, description="PDF文档标题")
    author: Optional[str] = Field(None, description="PDF文档作者")
    pages: List[PDFPageContent] = Field(default_factory=list, description="每页文本内容列表")
    full_text: str = Field("", description="合并后的完整文本")
    error_message: Optional[str] = Field(None, description="失败时的错误信息")


class PaperSearchInput(BaseModel):
    query: str = Field(..., description="检索关键词，可以是论文标题、DOI、研究主题或作者名")
    max_results: int = Field(10, ge=1, le=50, description="返回结果最大数量，默认10条，范围1-50")
    year_from: Optional[int] = Field(None, ge=1900, le=2100, description="起始年份过滤")
    year_to: Optional[int] = Field(None, ge=1900, le=2100, description="结束年份过滤")


class PaperSearchResult(BaseModel):
    title: str = Field(..., description="论文标题")
    authors: List[str] = Field(default_factory=list, description="作者列表")
    year: Optional[int] = Field(None, description="发表年份")
    venue: Optional[str] = Field(None, description="发表期刊/会议")
    doi: Optional[str] = Field(None, description="DOI编号")
    abstract: Optional[str] = Field(None, description="论文摘要")
    url: Optional[str] = Field(None, description="论文链接")
    citations: Optional[int] = Field(None, description="引用次数")


class PaperSearchOutput(BaseModel):
    success: bool = Field(..., description="是否检索成功")
    query: str = Field(..., description="原始检索关键词")
    total_hits: int = Field(0, description="总命中数")
    results: List[PaperSearchResult] = Field(default_factory=list, description="检索结果列表")
    error_message: Optional[str] = Field(None, description="失败时的错误信息")
