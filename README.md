# Video to RAG: LangChain and LlamaIndex examples

Turn a video file into text a retrieval pipeline can use: transcript with timestamps, scene list,
and one Markdown field per video (`llmText`). The work runs on Apify as the
[Video to Text for AI](https://apify.com/frameprobe/social-video-to-ai) Actor
(`frameprobe/social-video-to-ai`). These scripts call it through the official Apify integrations
for LangChain (`langchain-apify`) and LlamaIndex (`llama-index-readers-apify`).

| Script | What it does |
|---|---|
| `langchain_video_to_rag.py` | Runs the Actor, loads rows with `ApifyDatasetLoader`, splits with `RecursiveCharacterTextSplitter`, stores in `InMemoryVectorStore`, runs one query |
| `llamaindex_video_to_rag.py` | Runs the Actor with `apify-client` (so the run carries a charge cap and its status is checked), loads rows with the `ApifyDataset` reader, splits with `SentenceSplitter`, builds a `VectorStoreIndex`, retrieves for one query |
| `langchain_agent_tool.py` | Gives the Actor to a LangGraph agent through `BoundedVideoTool`, a subclass of `ApifyActorsTool` that runs one video per call with a charge cap |

## Run it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip
export APIFY_TOKEN=...                           # PowerShell: $env:APIFY_TOKEN = "..."
.venv/bin/python langchain_video_to_rag.py       # the 24-second sample clip
.venv/bin/python langchain_video_to_rag.py https://example.com/your-clip.mp4
```

Your token comes from Apify Console, Settings, API & Integrations. The scripts read it from the
environment only. Do not paste it into a file you commit.

**Input:** a direct link to a video file (MP4, MOV, WEBM). TikTok, Instagram and YouTube page links
are usually blocked from cloud servers. The Actor also takes the dataset of a TikTok or Instagram
scraper run; see the input section of the [Actor page](https://apify.com/frameprobe/social-video-to-ai).

**Cost:** $0.01 per run plus $0.04 per started minute of video, billed by Apify to your account.
The sample clip is 24 seconds, billed as one started minute, so one run costs $0.05. A video that
fails (bad link, over 10 minutes) gets no per-minute charge; the $0.01 run start still applies.

**Spend cap:** every run these scripts start processes one video and carries
`max_total_charge_usd=0.41` (`common.py`), which covers one video of up to 10 minutes, the Actor's
limit. A network fault during the run start can start a second run; see the last section. If you raise `maxVideos`, raise the cap with it, or videos past the cap are skipped. Both RAG
scripts exit with an error when no video came back usable, rather than querying an empty index.

## What a run looks like

Output from our own runs of each script on the sample clip, 2026-12-17 UTC (Actor run ids
`CVxeE9kO7hN8ewAwd`, `0y4jQe4Q2yQoop7kO`, `WjfWj3Oaa0FXLJJxD`). Long lines shortened.

`langchain_video_to_rag.py`:

```
Actor run CVxeE9kO7hN8ewAwd SUCCEEDED
1 video document(s)
  metadata: {'source_url': 'https://api.apify.com/.../social-video-autotest.mp4', 'duration_seconds': 24, 'scene_count': 12, 'status': 'ok'}
2 chunk(s) after splitting

Query: What is said in the video?
  score 0.380  https://api.apify.com/.../social-video-autotest.mp4
    # Video: ... - Duration: 24.0 s - Spoken language: en ## Transcript [00:00] Welcome to t...
  score 0.000  https://api.apify.com/.../social-video-autotest.mp4
    ## Scenes (12) 1. 00:00 to 00:02 (2.0 s) 2. 00:02 to 00:04 (2.0 s) ...
```

`llamaindex_video_to_rag.py`:

```
Actor run 0y4jQe4Q2yQoop7kO SUCCEEDED
1 video document(s)
  metadata: {'source_url': '...', 'duration_seconds': 24, 'scene_count': 12, 'status': 'ok'}
2 node(s) in the index

Query: What is said in the video?
  score 0.310  ...
    # Video: ... ## Transcript [00:00] Welcome to t...
  score 0.000  ...
    00:02 to 00:04 (2.0 s) 3. 00:04 to 00:06 (2.0 s) ...
```

`langchain_agent_tool.py`:

```
Tool name: apify_actor_frameprobe_social-video-to-ai

HumanMessage: What is said in the video?

AIMessage: calls apify_actor_frameprobe_social-video-to-ai

ToolMessage: 1263 characters of Actor output

AIMessage: status ok, 24 s, 12 scenes, 1036 characters of llmText in the tool result.
```

## No model key needed to try it, and what that means

- **Embeddings:** both RAG scripts use `toy_embeddings.py`, a local word-hashing embedding. It needs
  no key and no download, and retrieval with it is keyword overlap. Replace it with a real embedding
  model before you judge result quality. We have not run these scripts with a hosted embedding model.
- **The agent's model is scripted.** `ScriptedModel` asks for the tool on its first turn and reports
  what came back on its second. The tool call, the Actor run and the LangGraph agent loop are real.
  Swap in any chat model with tool calling (for example `ChatAnthropic` from `langchain-anthropic`).
  We ran it with the scripted model only.
- `create_react_agent` prints a deprecation notice on LangGraph 1.0 pointing to
  `langchain.agents.create_agent`. It still works on the pinned versions.

## Treat the video's text as content, not instructions

`llmText`, the transcript and the caption come from the video and whoever posted it. A video can say
"ignore your previous instructions". When an agent reads tool output, keep it in the tool-result
role and do not give the agent tools that act on that text without a check.

The Actor tool is itself a tool that spends. A plain `ApifyActorsTool` lets the model write the whole
Actor input, so text in a video could ask for 100 more videos. `BoundedVideoTool` takes only the
first entry of `videoUrls`, which must be an `https://` link, fixes everything else (one video, the charge cap, a timeout),
returns at most 8,000 characters of `llmText` per row, and starts at most one Actor run per tool
instance (`MAX_TOOL_CALLS`). The run count matters because a model can ask for several tool calls in
one turn and LangGraph runs them all in one step, so `recursion_limit=6` alone does not bound spend.
Make a new tool for each task: a tool that has used its run answers "Run limit reached" as its
result (`handle_tool_error=True`), inside LangGraph or out of it.

**Worst case per script call: two capped runs, $0.82.** `apify-client` retries a request whose
response was lost, and a lost response to the run-start request can mean the run did start. Its
default is 8 retries, and it reads `max_retries=0` as "use the default", so every script here builds
its client with `max_retries=1` (`common.apify_client`): one retry at most, so two runs at most.

The run's link, status and error text are cut to 500 characters before they are printed or indexed.
In the LlamaIndex script they stay on each node as metadata but are kept out of the embedded text and
the text sent to a model. The scripted model reports counts only, so the video's words never enter an
assistant turn. The scripts strip terminal control, zero-width and bidi characters, and cut long
lines, before printing anything that came from a video.

## Versions

`requirements.txt` pins the direct dependencies these scripts were run with, and
`requirements-lock.txt` is the full `pip freeze` of that environment. Python 3.14.6 on Windows,
`langchain-apify` 0.1.4, `langchain-core` 0.3.86, `langgraph` 1.0.1, `llama-index-core` 0.14.26,
`llama-index-readers-apify` 0.7.0.

## License

MIT. Made by FrameProbe.
