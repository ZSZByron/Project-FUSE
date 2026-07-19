"""
FUSE M4 User Interface - Gradio Blocks

User-facing interface for the FUSE sentiment governance system.
Communicates with M4 API via HTTP (httpx) - no direct imports of orchestrator.
"""
import os
import uuid
from typing import Tuple, Optional

import gradio as gr
import httpx


# Configuration from environment and defaults
API_URL = os.getenv("M4_API_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("M4_API_KEY", "")
TIMEOUT = float(os.getenv("M4_TIMEOUT", "45.0"))


async def submit_text(text: str, session_id: str) -> Tuple[str, str, str, str, str]:
    """
    Submit text to M4 API and return formatted results.
    
    Args:
        text: User comment text to analyze
        session_id: Session identifier (auto-generated if empty)
        
    Returns:
        Tuple of (perception_output, session_id, cognition_output, routing_output, llm_response)
    """
    if not session_id:
        session_id = str(uuid.uuid4())[:8]
    
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        try:
            response = await client.post(
                f"{API_URL}/analyze",
                json={"text": text, "session_id": session_id},
                headers=headers
            )
            
            if response.status_code != 200:
                error_msg = f"API Error: {response.status_code} - {response.text}"
                return error_msg, session_id, "", "", ""
            
            data = response.json()
            
            # Check for blocked content
            if data.get("blocked"):
                return "您的消息已被安全过滤，请修改后重新提交。", session_id, "", "", ""
            
            # Extract and format perception layer
            perception = _format_perception(data.get("perception", {}))
            
            # Extract and format cognition layer
            cognition = _format_cognition(data.get("cognition", {}))
            
            # Extract and format routing layer
            routing = _format_routing(data.get("routing", {}))
            
            # Extract LLM response
            llm_response = data.get("response", {}).get("llm_response", "")
            
            return perception, session_id, cognition, routing, llm_response
            
        except httpx.ConnectError:
            return "❌ API服务未启动，请先运行 API 服务。", session_id, "", "", ""
        except httpx.TimeoutException:
            return "❌ API请求超时，请稍后重试。", session_id, "", "", ""
        except Exception as e:
            return f"❌ 错误: {str(e)}", session_id, "", "", ""


def _format_perception(perception: dict) -> str:
    """Format perception layer output."""
    emotion = perception.get("emotion", {})
    intent = perception.get("intent", {})
    
    lines = ["### 感知层"]
    lines.append(f"**情绪**: 正面={emotion.get('正面', 0):.2f} 中性={emotion.get('中性', 0):.2f} 负面={emotion.get('负面', 0):.2f}")
    lines.append(f"**意图**: 投诉={intent.get('投诉', 0):.2f} 咨询={intent.get('咨询', 0):.2f} 建议={intent.get('建议', 0):.2f} 表扬={intent.get('表扬', 0):.2f}")
    
    return "\n".join(lines)


def _format_cognition(cognition: dict) -> str:
    """Format cognition layer output."""
    lines = ["### 认知层"]
    lines.append(f"**情绪趋势**: {cognition.get('emotion_trend', 'unknown')}")
    lines.append(f"**情绪强度**: {cognition.get('emotion_intensity', 0):.2f}")
    lines.append(f"**对话轮次**: {cognition.get('turn_number', 0)}")
    
    risk_flags = cognition.get('risk_flags', [])
    lines.append(f"**风险标记**: {', '.join(risk_flags) if risk_flags else '无'}")
    
    return "\n".join(lines)


def _format_routing(routing: dict) -> str:
    """Format routing layer output."""
    lines = ["### 路由层"]
    lines.append(f"**路由**: {routing.get('route', '')}")
    lines.append(f"**法则**: {routing.get('rule_desc', '')}")
    lines.append(f"**置信度**: {routing.get('route_confidence', 0):.2f}")
    
    return "\n".join(lines)


def create_user_ui() -> gr.Blocks:
    """
    Create and configure the Gradio Blocks user interface.
    
    Returns:
        Configured Gradio Blocks demo
    """
    with gr.Blocks(
        title="FUSE 舆情治理系统",
        theme=gr.themes.Soft(),
        css=("""
            .gradio-container {
                max-width: 1200px !important;
                margin: auto !important;
            }
            .markdown {
                text-align: left !important;
            }
        """)
    ) as demo:
        gr.Markdown("# FUSE 舆情治理系统")
        gr.Markdown("输入用户评论，系统将通过感知→认知→路由→响应全链路处理。")
        
        with gr.Row():
            text_input = gr.Textbox(
                label="用户评论",
                placeholder="请输入评论内容...",
                lines=3
            )
        
        with gr.Row():
            session_input = gr.Textbox(
                label="会话ID（可选）",
                placeholder="留空自动生成",
                scale=1
            )
            submit_btn = gr.Button(
                "提交分析",
                variant="primary",
                scale=1
            )
        
        with gr.Row():
            perception_out = gr.Markdown(label="感知层")
        
        with gr.Row():
            cognition_out = gr.Markdown(label="认知层")
            routing_out = gr.Markdown(label="路由层")
        
        with gr.Row():
            response_out = gr.Markdown(label="LLM 响应")
        
        # Wire up the submit button
        submit_btn.click(
            fn=submit_text,
            inputs=[text_input, session_input],
            outputs=[perception_out, session_input, cognition_out, routing_out, response_out]
        )
    
    return demo


if __name__ == "__main__":
    demo = create_user_ui()
    demo.launch(
        server_port=int(os.getenv("USER_UI_PORT", "7860")),
        server_name=os.getenv("SERVER_NAME", "127.0.0.1"),
    )