"""
PipelineContext TypedDict

Defines the data flow context for the router pipeline.
Uses TypedDict (not dataclass) to preserve dict-style access
for downstream consumers (result['route'], result['rule_id'], etc.).
"""

from typing import TypedDict, Dict


class PipelineContext(TypedDict, total=False):
    """
    Pipeline data flow context.

    All fields are optional (total=False) because route() builds
    the context incrementally: predict → match → verify → bind → llm.
    """
    text: str
    prob_dict: Dict
    route: str
    verified_info: Dict
    rule_id: int
    rule_desc: str
    prompt: str
    llm_response: str
