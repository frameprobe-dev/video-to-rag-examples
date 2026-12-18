"""Give social-video-to-ai to a LangChain agent as a tool, with a spend cap the model cannot lift.

    python langchain_agent_tool.py                       # the 24-second sample clip
    python langchain_agent_tool.py https://.../clip.mp4  # your own direct video link

Needs APIFY_TOKEN in the environment. $0.05 on the sample clip, billed by Apify.

The chat model here is SCRIPTED so the example runs with no model key: on its first turn it asks
for the tool, on its second it reports what came back. The tool call, the Actor run and the
agent loop are all real. To use a real model, replace ScriptedModel() with any chat model that
supports tool calling, for example ChatAnthropic(model=...) from langchain-anthropic.

Why the tool is bounded: a plain ApifyActorsTool lets the model write the whole Actor input, and
the transcript the model reads back is text anyone could have put in a video. So BoundedVideoTool
runs one video per call, from the first entry of videoUrls (which must be an https link), with a
charge cap. It also
refuses after MAX_TOOL_CALLS calls per tool instance, because a model can ask for several tool calls
in one turn and LangGraph runs them all in a single step, so a step limit alone does not bound the
number of paid runs. The tool's client retries a request at most once (common.MAX_RETRIES), and a
retried run start can start a second run, so the worst case for one agent run is
MAX_TOOL_CALLS x 2 x $0.41.
"""
from __future__ import annotations

import json
import threading
from typing import Any

from langchain_apify import ApifyActorsTool
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import ToolException
from langgraph.prebuilt import create_react_agent
from pydantic import PrivateAttr

from common import (ACTOR_ID, MAX_CHARGE_USD, QUESTION, RUN_TIMEOUT_SECS, apify_client, apify_token,
                    field, printable, run_input, video_url_from_argv)

MAX_LLM_TEXT_CHARS = 8_000
AGENT_STEP_LIMIT = 6  # LangGraph recursion_limit: enough for one tool call and an answer
MAX_TOOL_CALLS = 1    # paid Actor runs one tool instance may start; make a new tool per task


class BoundedVideoTool(ApifyActorsTool):
    """ApifyActorsTool, but the model only chooses the video link. Everything that sets the bill
    (how many videos, scraper inputs, the charge cap, how many runs) is fixed here, whatever the
    model sends."""

    _calls: int = PrivateAttr(default=0)
    _lock: Any = PrivateAttr(default_factory=threading.Lock)

    def __init__(self, actor_id: str, apify_api_token: str, **kwargs: Any) -> None:
        # A refusal comes back to the model as the tool's answer, inside LangGraph or out of it.
        kwargs.setdefault("handle_tool_error", True)
        super().__init__(actor_id, apify_api_token=apify_api_token, **kwargs)
        self._apify_client = apify_client(apify_api_token)  # retries once at most, see MAX_RETRIES

    def _run_actor(self, model_input: dict) -> list[dict]:
        urls = model_input.get("videoUrls") if isinstance(model_input, dict) else None
        try:
            safe_input = run_input(urls[0] if isinstance(urls, list) and urls else None)
        except ValueError as exc:
            raise ToolException(str(exc)) from None
        with self._lock:  # parallel tool calls from one model turn run on separate threads
            if self._calls >= MAX_TOOL_CALLS:
                raise ToolException(f"Run limit reached: this tool starts at most {MAX_TOOL_CALLS} "
                                    "Actor run(s). Answer from the results you already have.")
            self._calls += 1
        run = self._apify_client.actor(self._actor_id).call(
            run_input=safe_input, max_total_charge_usd=MAX_CHARGE_USD, timeout_secs=RUN_TIMEOUT_SECS)
        if not run or run.get("status") != "SUCCEEDED":
            raise ToolException(f"Actor run did not succeed: {run and run.get('status')}")
        rows = self._apify_client.dataset(run["defaultDatasetId"]).list_items(clean=True).items
        return [{
            "sourceUrl": field(row.get("sourceUrl") or row.get("url")),
            "status": field(row.get("status")),
            "error": field(row.get("error")),
            "durationSeconds": row.get("durationSeconds"),
            "sceneCount": row.get("sceneCount"),
            "llmText": str(row.get("llmText") or "")[:MAX_LLM_TEXT_CHARS],
        } for row in rows]


class ScriptedModel(BaseChatModel):
    """Turn 1: call the tool. Turn 2: report what came back. No network, no key."""

    tool_name: str = ""
    video_url: str = ""

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kw) -> ChatResult:
        results = [m for m in messages if isinstance(m, ToolMessage)]
        if not results:
            reply = AIMessage(content="", tool_calls=[{
                "name": self.tool_name, "args": {"run_input": {"videoUrls": [self.video_url]}},
                "id": "call_1",
            }])
        else:
            reply = AIMessage(content=summarise(results[-1].content))
        return ChatResult(generations=[ChatGeneration(message=reply)])


def summarise(tool_output: Any) -> str:
    """Counts only. The video's own words stay in the tool result, never copied into our turn."""
    try:
        rows = json.loads(tool_output) if isinstance(tool_output, str) else tool_output
    except ValueError:
        return "The tool returned text that is not a list of rows."
    if not isinstance(rows, list) or not rows:
        return "The tool returned no rows."
    lines = [
        f"status {row.get('status')}, {row.get('durationSeconds')} s, {row.get('sceneCount')} scenes, "
        f"{len(str(row.get('llmText') or ''))} characters of llmText in the tool result."
        for row in rows if isinstance(row, dict)
    ]
    return "\n".join(lines) or "The tool returned no usable rows."


def main() -> None:
    tool = BoundedVideoTool(ACTOR_ID, apify_api_token=apify_token())
    tool.description += (" Processes ONE video per call: the first entry of videoUrls, which must be"
                         " an https link. Other input fields are ignored.")
    print(f"Tool name: {tool.name}")

    model = ScriptedModel(tool_name=tool.name, video_url=video_url_from_argv())
    agent = create_react_agent(model, [tool])
    state = agent.invoke({"messages": [HumanMessage(content=QUESTION)]},
                         config={"recursion_limit": AGENT_STEP_LIMIT})

    for message in state["messages"]:
        kind = type(message).__name__
        if isinstance(message, AIMessage) and message.tool_calls:
            print(f"\n{kind}: calls {message.tool_calls[0]['name']}")
        elif isinstance(message, ToolMessage):
            print(f"\n{kind}: {len(str(message.content))} characters of Actor output")
        else:
            print(printable(f"\n{kind}: {message.content}"))


if __name__ == "__main__":
    main()
