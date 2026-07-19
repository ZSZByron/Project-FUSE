"""
FUSE M4 Admin Interface - Gradio Blocks

Administrative interface for the FUSE sentiment governance system.
Provides session querying, decision explanation, and emotion trend analysis.
Communicates with M4 API via HTTP (httpx) - no direct imports of orchestrator.
"""
import os
from typing import Tuple, Optional

import gradio as gr
import httpx


# Configuration from environment and defaults
API_URL = os.getenv("M4_API_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("M4_API_KEY", "")
TIMEOUT = float(os.getenv("M4_TIMEOUT", "10.0"))


def compute_emotion_score(prob_dict_emotion: dict) -> float:
    """
    Calculate negative emotion expectation value (NOT max probability).
    
    Uses expectation formula with sentiment weights:
    - 正面 = +1
    - 中性 = 0
    - 负面 = -1
    
    Formula: E = 1*P_pos + 0*P_neu - 1*P_neg
    
    Range: -1.0 (pure negative) to +1.0 (pure positive)
    
    Args:
        prob_dict_emotion: Dictionary with emotion probabilities
        
    Returns:
        Float emotion score in range [-1.0, +1.0]
    """
    if not prob_dict_emotion:
        return 0.0
    
    return (
        1.0 * prob_dict_emotion.get("正面", 0) +
        0.0 * prob_dict_emotion.get("中性", 0) +
        (-1.0) * prob_dict_emotion.get("负面", 0)
    )


def build_decision_explanation(data: dict) -> str:
    """
    Build human-readable decision explanation from session data.
    
    Args:
        data: Session data dictionary from API
        
    Returns:
        Formatted markdown string with decision explanation
    """
    routing = data.get("routing", {})
    cognition = data.get("cognition", {})
    response_layer = data.get("response", {})
    
    lines = ["### 决策解释"]
    lines.append(f"**路由路径**: {routing.get('route', 'unknown')}")
    lines.append(f"**匹配法则**: {routing.get('rule_desc', 'N/A')} (rule_id={routing.get('rule_id', 'N/A')})")
    lines.append(f"**路由置信度**: {routing.get('route_confidence', 0):.2f}")
    lines.append(f"**情绪趋势**: {cognition.get('emotion_trend', 'unknown')}")
    lines.append(f"**风险标记**: {', '.join(cognition.get('risk_flags', [])) or '无'}")
    
    guard_passed = response_layer.get('guard_passed', True)
    guard_reason = response_layer.get('guard_reason', '')
    lines.append(f"**Guard检查**: {'通过' if guard_passed else '未通过'} - {guard_reason}")
    
    return "\n\n".join(lines)


async def query_session(session_id: str) -> Tuple[str, str, Optional[dict]]:
    """
    Query session history from M4 API.
    
    Args:
        session_id: Session identifier to query
        
    Returns:
        Tuple of (decision_explanation, emotion_score_text, session_data)
    """
    if not session_id.strip():
        return "请输入会话ID", "", None
    
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        try:
            response = await client.get(
                f"{API_URL}/history/{session_id}",
                headers=headers
            )
            
            if response.status_code == 404:
                return f"会话 '{session_id}' 不存在（可能已过期或LRU驱逐）", "", None
            
            if response.status_code != 200:
                return f"API错误: {response.status_code}", "", None
            
            result = response.json()
            data = result.get("data", {})
            
            # Build decision explanation
            explanation = build_decision_explanation(data)
            
            # Calculate emotion score
            emotion = data.get("emotion", {})
            score = compute_emotion_score(emotion)
            
            # Determine sentiment label
            if score > 0.1:
                sentiment = "正面"
            elif score < -0.1:
                sentiment = "负面"
            else:
                sentiment = "中性"
            
            score_text = f"情绪得分: {score:.2f} ({sentiment})"
            
            return explanation, score_text, data
            
        except httpx.ConnectError:
            return "❌ API服务未启动", "", None
        except httpx.TimeoutException:
            return "❌ API请求超时", "", None
        except Exception as e:
            return f"❌ 错误: {str(e)}", "", None


def create_admin_ui() -> gr.Blocks:
    """
    Create and configure the Gradio Blocks admin interface.
    
    Returns:
        Configured Gradio Blocks demo
    """
    with gr.Blocks(
        title="FUSE 管理面板",
        theme=gr.themes.Default(),
        css=("""
            .gradio-container {
                max-width: 1400px !important;
                margin: auto !important;
            }
            .markdown {
                text-align: left !important;
            }
        """)
    ) as demo:
        gr.Markdown("# FUSE 管理决策面板")
        
        with gr.Tab("会话查询"):
            with gr.Row():
                session_query = gr.Textbox(
                    label="会话ID",
                    placeholder="输入会话ID查询历史",
                    scale=3
                )
                query_btn = gr.Button("查询", scale=1)
            
            explanation_out = gr.Markdown(label="决策解释")
            emotion_score_out = gr.Markdown(label="情绪得分")
            
            # Wire up query button
            query_btn.click(
                fn=query_session,
                inputs=[session_query],
                outputs=[explanation_out, emotion_score_out, gr.State()]
            )
        
        with gr.Tab("说明"):
            gr.Markdown("""
            ## 管理面板说明
            
            - **会话查询**: 输入会话ID查看历史决策数据
            - **情绪得分**: 使用负面情绪期望值 (正面=1, 中性=0, 负面=-1)
            - 会话数据在内存中保留30分钟 (TTL=1800s)
            - 超过1000个会话时，最旧的会被LRU驱逐
                
            ## 架构约束
                
            - workers=1 (单进程内存闭环)
            - 不使用 Redis
            - Gradio 通过 HTTP 调用 API (跨进程隔离)
            """)
    
    return demo


if __name__ == "__main__":
    demo = create_admin_ui()
    demo.launch(
        server_port=int(os.getenv("ADMIN_UI_PORT", "7861")),
        server_name=os.getenv("SERVER_NAME", "127.0.0.1"),
    )