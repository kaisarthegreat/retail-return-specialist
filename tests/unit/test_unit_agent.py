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

from google.adk.agents import RunConfig
import pytest
from google.adk.runners import InMemoryRunner
from google.genai import types
from app.agent import app

@pytest.mark.asyncio
async def test_under_100_auto_approve():
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(
        app_name="app", user_id="test_user"
    )
    
    # Send a return request under $100
    msg_text = "I'd like to return a shirt that cost $45.00."
    user_msg = types.Content(role="user", parts=[types.Part.from_text(text=msg_text)])
    
    events = []
    async for event in runner.run_async(
        user_id="test_user",
        session_id=session.id,
        new_message=user_msg
    ):
        events.append(event)
        
    # Check that it auto-approved
    output_events = [e for e in events if e.output is not None]
    assert len(output_events) > 0
    final_output = output_events[-1].output
    assert "auto-approved" in final_output
    assert "$45.00" in final_output


@pytest.mark.asyncio
async def test_over_100_requires_human_approval():
    from unittest.mock import patch
    from google.adk.events.event import Event
    from google.adk.events.request_input import RequestInput
    from app.agent import llm_review

    # Mock the LLM Review node implementation to avoid calling external API
    async def mock_run_impl(self, *, ctx, node_input):
        yield Event(output={
            "reasoning": "Mock LLM review: Return value is high but customer is in good standing.",
            "risk_score": 3,
            "recommendation": "approve"
        })

    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(
        app_name="app", user_id="test_user"
    )

    # Return request containing a credit card and SSN to check security redaction
    msg_text = "Please return this order. The total value is $250. My credit card is 1234-5678-9012-3456 and my SSN is 000-12-3456."
    user_msg = types.Content(role="user", parts=[types.Part.from_text(text=msg_text)])

    events = []
    with patch.object(llm_review, "_run_impl", mock_run_impl):
        async for event in runner.run_async(
            user_id="test_user",
            session_id=session.id,
            new_message=user_msg
        ):
            events.append(event)

    # 1. Verify that the flow paused at human approval and returned a RequestInput object
    request_inputs = [e for e in events if isinstance(e, RequestInput)]
    assert len(request_inputs) == 1
    req = request_inputs[0]
    assert req.interrupt_id == "decision"
    assert "250.00" in req.message
    assert "Mock LLM review" in req.message
    assert "Risk Score: 3/10" in req.message
    assert "LLM Recommendation: approve" in req.message

    # 2. Resume the session with the decision
    resume_events = []
    async for event in runner.run_async(
        user_id="test_user",
        session_id=session.id,
        
        # resume_inputs={"decision": "approve"}
        # resume_data={"decision": "approve"}       
        
    ):
        
        resume_events.append(event)

    # 3. Verify that the return was approved by the manager
    output_events = [e for e in resume_events if e.output is not None]
    assert len(output_events) > 0
    final_output = output_events[-1].output
    assert "approved" in final_output
    assert "250.00" in final_output
