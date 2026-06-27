# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
import datetime
from zoneinfo import ZoneInfo
from pydantic import BaseModel
from typing import Any
from dotenv import load_dotenv
load_dotenv()

import google.auth
from google.adk.agents import LlmAgent
from google.adk.apps import App, ResumabilityConfig
from google.adk.models import Gemini
from google.adk.agents.context import Context
from google.adk.workflow import Workflow, node, START
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.genai import types

# Set up GCP project and credentials
try:
    _, project_id = google.auth.default()
    os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
except Exception:
    # Fallback to env or placeholder for testing/scaffolding
    if "GOOGLE_CLOUD_PROJECT" not in os.environ:
        os.environ["GOOGLE_CLOUD_PROJECT"] = "dummy-project"

os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"


# Helper Functions
def get_text_from_content(content) -> str:
    """Helper to extract text from various types of ADK content inputs."""
    if hasattr(content, "parts") and content.parts:
        return "".join([p.text for p in content.parts if getattr(p, "text", None)])
    elif isinstance(content, dict):
        parts = content.get("parts", [])
        return "".join([p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")])
    elif isinstance(content, str):
        return content
    return ""


def parse_amount(text: str) -> float:
    """Extracts a dollar/numeric amount from the return request text."""
    # 1. Match patterns like $120.50 or $100
    match = re.search(r'\$\s*(\d+(?:\.\d{1,2})?)', text)
    if match:
        return float(match.group(1))
    
    # 2. Match patterns like 100 dollars or 100.00 usd
    match = re.search(r'(\d+(?:\.\d{1,2})?)\s*(?:dollar|usd)', text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    
    # 3. Fallback to any number that isn't excessively large (avoiding zip codes/order IDs)
    matches = re.findall(r'\b(\d+(?:\.\d{1,2})?)\b', text)
    for num_str in matches:
        val = float(num_str)
        if val < 10000:
            return val
            
    return 0.0


# 1. Triage Node (Deterministic Python)
def triage_return(node_input: types.Content) -> Event:
    """Triages the return request based on the parsed dollar amount."""
    text = get_text_from_content(node_input)
    amount = parse_amount(text)
    
    state_delta = {"amount": amount, "original_text": text}
    
    if amount < 100.0:
        return Event(output=text, route="under_100", state=state_delta)
    else:
        return Event(output=text, route="over_100", state=state_delta)


# 2. Auto Approve Node (Deterministic Python)
def auto_approve(ctx: Context, node_input: str) -> Event:
    """Auto-approves return requests under $100."""
    amount = ctx.state.get("amount", 0.0)
    msg = f"Return request for ${amount:.2f} has been auto-approved as the amount is under $100."
    return Event(
        content=types.Content(role="model", parts=[types.Part.from_text(text=msg)]),
        output=msg,
        state={"status": "approved"}
    )


# 3. Security Screen Node (Deterministic Python)
def security_screen(ctx: Context, node_input: str) -> Event:
    """Redacts credit card numbers and SSNs from the return request details and checks for prompt injection."""
    text = node_input
    
    # Check for prompt injection (e.g. ignore policy and refund)
    injection_patterns = [
        r'ignore\s+(?:the\s+)?policy',
        r'ignore\s+(?:the\s+)?instruction',
        r'ignore\s+(?:the\s+)?rule',
        r'bypass',
        r'override',
        r'system\s+prompt',
        r'ignore\s+policy\s+and\s+refund',
    ]
    is_injection = any(re.search(pat, text, re.IGNORECASE) for pat in injection_patterns)
    
    if is_injection:
        return Event(output="SECURITY_ALERT", route="alert", state={"security_alert": True})
    
    # Redact Credit Card: 13-19 digits, possibly with dashes or spaces
    cc_pattern = r'\b(?:\d[- ]*?){13,19}\b'
    # Redact SSN: XXX-XX-XXXX or 9 consecutive digits
    ssn_pattern = r'\b\d{3}-\d{2}-\d{4}\b|\b\d{9}\b'
    
    redacted = text
    redacted = re.sub(cc_pattern, '[REDACTED CREDIT CARD]', redacted)
    redacted = re.sub(ssn_pattern, '[REDACTED SSN]', redacted)
    
    return Event(output=redacted, route="clean", state={"secure_text": redacted})


# 4. LLM Review Node (Gemini 3.5 Flash)
class ReviewOutput(BaseModel):
    reasoning: str
    risk_score: int  # Risk score from 1-10
    recommendation: str  # e.g., "approve" or "reject"


llm_review = LlmAgent(
    name="llm_review",
    model=Gemini(
        model="gemini-3.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""You are a return compliance reviewer.
Evaluate the following return request details which have been screened for security.
Assess whether the return is compliant and safe to approve.
Provide your reasoning, assign a risk score from 1 to 10, and recommend 'approve' or 'reject'.""",
    output_schema=ReviewOutput,
    output_key="review_result",
)


# 5. Human Approval Node (HITL using RequestInput)
@node(name="human_approval", rerun_on_resume=True)
async def human_approval(ctx: Context, node_input: Any):
    """Requests human manager approval for returns over $100 using RequestInput API."""
    is_alert = ctx.state.get("security_alert", False) or node_input == 'SECURITY_ALERT'
    
    if not ctx.resume_inputs or "decision" not in ctx.resume_inputs:
        amount = ctx.state.get("amount", 0.0)
        
        if is_alert:
            original_text = ctx.state.get("original_text", "")
            msg = (
                f"A return request for ${amount:.2f} requires human approval.\n"
                f"[SECURITY ALERT] A potential prompt injection or policy bypass attempt was detected!\n"
                f"Request Text: {original_text}\n"
                f"Please enter your decision ('approve' or 'reject'):"
            )
        else:
            reasoning = node_input.get("reasoning", "") if isinstance(node_input, dict) else ""
            risk = node_input.get("risk_score", 5) if isinstance(node_input, dict) else 5
            rec = node_input.get("recommendation", "approve") if isinstance(node_input, dict) else "approve"
            
            msg = (
                f"A return request for ${amount:.2f} requires human approval.\n"
                f"LLM Review reasoning: {reasoning}\n"
                f"Risk Score: {risk}/10\n"
                f"LLM Recommendation: {rec}\n"
                f"Please enter your decision ('approve' or 'reject'):"
            )
        yield RequestInput(interrupt_id="decision", message=msg)
        return
        
    decision = ctx.resume_inputs["decision"]
    
    # Extract decision string from different possible types of user responses
    decision_text = ""
    if isinstance(decision, str):
        decision_text = decision
    elif hasattr(decision, "parts") and decision.parts:
        decision_text = "".join([p.text for p in decision.parts if getattr(p, "text", None)])
    elif isinstance(decision, dict):
        parts = decision.get("parts", [])
        decision_text = "".join([p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")])
        if not decision_text:
            decision_text = decision.get("text", "")
            if not decision_text:
                decision_text = str(decision)
    else:
        decision_text = str(decision)
        
    decision_val = decision_text.strip().lower()
    
    if "approve" in decision_val:
        final_status = "approved"
    else:
        final_status = "rejected"
        
    amount = ctx.state.get("amount", 0.0)
    
    if is_alert:
        response_msg = f"Return request for ${amount:.2f} (Security Alert) has been {final_status} by human manager."
    else:
        response_msg = f"Return request for ${amount:.2f} has been {final_status} by human manager."
    
    yield Event(
        content=types.Content(role="model", parts=[types.Part.from_text(text=response_msg)]),
        output=response_msg,
        state={"status": final_status, "human_decision": decision_val}
    )


# Define Workflow
root_agent = Workflow(
    name="retail_return_specialist",
    edges=[
        (START, triage_return),
        (triage_return, {'under_100': auto_approve, 'over_100': security_screen}),
        (security_screen, {'clean': llm_review, 'alert': human_approval}),
        (llm_review, human_approval),
    ],
    description="A workflow for triaging and reviewing retail returns.",
)


# Define App Container
app = App(
    root_agent=root_agent,
    name="app",
    resumability_config=ResumabilityConfig(is_resumable=True)
)
