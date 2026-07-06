"""
GLM-OCR Client — 文档/图片 OCR 识别

基于智谱 GLM-OCR 模型的 OCR 客户端，支持图片和 PDF 文档解析。
通过 httpx 调用 /paas/v4/layout_parsing 端点。

API 文档: https://docs.bigmodel.cn/cn/guide/models/vlm/glm-ocr

输入: 图片 URL / base64 / PDF URL / PDF base64
输出: Markdown 格式文本 + 布局详情

使用方式:
    from src.shared.ocr_client import OCRClient

    client = OCRClient()
    result = await client.recognize("https://example.com/image.png")
    print(result.markdown)
"""

from __future__ import annotations

import asyncio
import base64
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class LayoutDetail:
    """单个布局元素（文本/图片/公式/表格）。"""

    index: int
    label: str  # "text" | "image" | "formula" | "table"
    content: str
    bbox: Optional[List[float]] = None  # [x1, y1, x2, y2] 归一化坐标


@dataclass
class OCRResult:
    """GLM-OCR 识别结果。"""

    markdown: str = ""
    layout_details: List[LayoutDetail] = field(default_factory=list)
    total_pages: int = 1
    page_sizes: List[Dict[str, int]] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    raw: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class OCRClient:
    """异步 GLM-OCR 客户端。

    复用 ZHIPU_API_KEY / ZHIPU_BASE_URL，调用 /paas/v4/layout_parsing 端点。

    支持的输入:
        - 图片 URL（JPG/PNG，单张 ≤ 10MB）
        - 图片 base64 编码
        - PDF URL（≤ 50MB，最大 100 页）
        - PDF base64 编码

    典型用法::

        client = OCRClient()
        result = await client.recognize("https://example.com/receipt.png")
        print(result.markdown)
    """

    DEFAULT_MODEL = "glm-ocr"
    ENDPOINT = "/paas/v4/layout_parsing"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key or os.getenv("ZHIPU_API_KEY", "")
        self.base_url = (
            base_url or os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api")
        ).rstrip("/")
        self.model = model or self.DEFAULT_MODEL
        self.timeout = timeout
        self.max_retries = max_retries

        if not self.api_key:
            raise ValueError(
                "GLM-OCR 需要 ZHIPU_API_KEY。"
                "请在 .env 中设置 ZHIPU_API_KEY，或通过构造函数传入 api_key。"
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def recognize(
        self,
        file: str,
        *,
        return_crop_images: bool = False,
        need_layout_visualization: bool = False,
        start_page_id: Optional[int] = None,
        end_page_id: Optional[int] = None,
    ) -> OCRResult:
        """识别图片或 PDF，返回结构化结果。

        Args:
            file: 图片/PDF 的 URL 或 base64 编码字符串。
                  若为文件路径，会自动读取并转为 base64。
            return_crop_images: 是否返回截图信息。
            need_layout_visualization: 是否返回布局可视化图片。
            start_page_id: PDF 起始页码（含）。
            end_page_id: PDF 结束页码（含）。

        Returns:
            OCRResult，包含 markdown 文本、布局详情、token 用量等。
        """
        file_value = self._resolve_file(file)

        payload: Dict[str, Any] = {
            "model": self.model,
            "file": file_value,
        }
        if return_crop_images:
            payload["return_crop_images"] = True
        if need_layout_visualization:
            payload["need_layout_visualization"] = True
        if start_page_id is not None:
            payload["start_page_id"] = start_page_id
        if end_page_id is not None:
            payload["end_page_id"] = end_page_id

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        url = f"{self.base_url}{self.ENDPOINT}"

        raw_response = await self._call_with_retry(url, headers, payload)
        return self._parse_response(raw_response)

    async def recognize_file(
        self,
        file_path: str,
        **kwargs: Any,
    ) -> OCRResult:
        """从本地文件路径识别（自动读取并 base64 编码）。

        Args:
            file_path: 本地文件路径（图片或 PDF）。
            **kwargs: 传递给 recognize() 的额外参数。

        Returns:
            OCRResult。
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        return await self.recognize(file_path, **kwargs)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_file(self, file: str) -> str:
        """将文件输入解析为 API 所需格式。

        - URL → 原样返回
        - base64 → 原样返回
        - 本地文件路径 → 读取并编码为 base64
        """
        # URL 判断：以 http/https 开头
        if file.startswith(("http://", "https://")):
            return file

        # 已经是 base64
        if self._looks_like_base64(file):
            return file

        # 本地文件路径 → 读取并 base64 编码
        path = Path(file)
        if path.exists():
            with open(path, "rb") as f:
                data = f.read()
            b64 = base64.b64encode(data).decode("utf-8")

            # 根据扩展名推断 MIME type
            ext = path.suffix.lower()
            mime_map = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".pdf": "application/pdf",
            }
            mime = mime_map.get(ext, "image/png")
            return f"data:{mime};base64,{b64}"

        # 无法识别，原样返回
        return file

    @staticmethod
    def _looks_like_base64(s: str) -> bool:
        """简单判断字符串是否像 base64 编码。"""
        if s.startswith("data:"):
            return True
        if len(s) < 100:
            return False
        # base64 只包含这些字符
        try:
            import re
            return bool(re.match(r'^[A-Za-z0-9+/=\s]+$', s.strip()))
        except Exception:
            return False

    async def _call_with_retry(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """带指数退避重试的 HTTP POST。"""
        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(url, json=payload, headers=headers)
                    response.raise_for_status()
                    return response.json()
            except httpx.HTTPStatusError as e:
                last_error = e
                # 4xx 错误不重试（客户端错误）
                if 400 <= e.response.status_code < 500:
                    raise RuntimeError(
                        f"GLM-OCR API 客户端错误 "
                        f"[{e.response.status_code}]: {e.response.text}"
                    ) from e
            except (httpx.TimeoutException, httpx.ConnectError) as e:
                last_error = e
            except Exception as e:
                last_error = e

            # 指数退避等待
            if attempt < self.max_retries - 1:
                wait = 2 ** attempt
                await asyncio.sleep(wait)

        raise RuntimeError(
            f"GLM-OCR API 调用失败（已重试 {self.max_retries} 次）: {last_error}"
        )

    @staticmethod
    def _parse_response(data: Dict[str, Any]) -> OCRResult:
        """解析 API 响应为 OCRResult。"""
        result = OCRResult(raw=data)
        result.markdown = data.get("md_results", "")

        # Token 用量
        usage = data.get("usage", {})
        result.tokens_in = int(usage.get("prompt_tokens", 0))
        result.tokens_out = int(usage.get("completion_tokens", 0))

        # 页面信息
        data_info = data.get("data_info", {})
        result.total_pages = int(data_info.get("num_pages", 1))
        pages = data_info.get("pages", [])
        for page in pages:
            result.page_sizes.append({
                "width": int(page.get("width", 0)),
                "height": int(page.get("height", 0)),
            })

        # 布局详情
        layout_details = data.get("layout_details", [])
        for page_elements in layout_details:
            if isinstance(page_elements, list):
                for elem in page_elements:
                    detail = LayoutDetail(
                        index=int(elem.get("index", 0)),
                        label=elem.get("label", "text"),
                        content=elem.get("content", ""),
                        bbox=elem.get("bbox_2d"),
                    )
                    result.layout_details.append(detail)

        return result


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    async def _test():
        image_url = sys.argv[1] if len(sys.argv) > 1 else \
            "https://cdn.bigmodel.cn/static/logo/introduction.png"

        client = OCRClient()
        result = await client.recognize(image_url)
        print(f"页数: {result.total_pages}")
        print(f"Token: in={result.tokens_in}, out={result.tokens_out}")
        print(f"Markdown 输出:\n{result.markdown}")

    asyncio.run(_test())
