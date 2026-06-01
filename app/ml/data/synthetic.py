"""
Synthetic labeled messages for Canvas ask-vs-agent intent.

Label convention: 0 = ask, 1 = agent

TRAIN_DATA  — used to fit the classifier
TEST_DATA   — held-out evaluation (not seen during training)
NUDGE_SCENARIOS — end-to-end checks for ask→agent nudge (journey → implement)
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Training set
# ---------------------------------------------------------------------------

TRAIN_DATA: list[tuple[str, int]] = [
    # ----- ask: platform / architecture (general) -----
    ("what is the integration hub", 0),
    ("how does temporal handle retries", 0),
    ("explain the difference between sse and websocket", 0),
    ("what does the decision api do", 0),
    ("how does the bff stream responses to canvas", 0),
    ("what is policy as code", 0),
    ("how does canvas know which mode is active", 0),
    ("compare langgraph and temporal for orchestration", 0),
    ("what data does enterprise memory hold", 0),
    ("can you describe the agent execution flow", 0),

    # ----- ask: journey / plan / r.ai canvas (primary product context) -----
    ("what is a journey in reinvention ai", 0),
    ("how do i create a journey in canvas", 0),
    ("explain how a journey maps to a plan", 0),
    ("what are the steps in my current journey", 0),
    ("summarize the journey we drafted in chat", 0),
    ("walk me through journey creation via chat", 0),
    ("what is ask mode versus agent mode in canvas", 0),
    ("when should i stay in ask mode for a journey", 0),
    ("what happens after i outline a plan in chat", 0),
    ("describe the journey workflow in r.ai", 0),
    ("what phases does a journey typically have", 0),
    ("can you review the journey outline we built", 0),
    ("what did we plan in this canvas session", 0),
    ("clarify step two of the onboarding journey", 0),
    ("how is a journey different from a one off task", 0),
    ("tell me what ready to implement means for a journey", 0),
    ("why would canvas nudge me toward agent mode", 0),
    ("what tools will this journey need at a high level", 0),
    ("is agent mode required to run a journey", 0),
    ("how does chat feed into journey planning", 0),
    ("what does the plan contain for this journey", 0),
    ("explain hitl in the context of a journey", 0),
    ("who owns the journey after it is created", 0),
    ("what is the canvas layer responsible for in a journey", 0),
    ("how do i edit the journey plan without executing", 0),
    ("describe what implementation means after planning", 0),
    ("what are the tradeoffs of planning in ask mode", 0),
    ("can you compare our journey to a typical integration hub rollout", 0),
    ("what prerequisites should the journey plan list", 0),
    ("how long should the planning phase of a journey take", 0),
    ("what steps did we capture in the journey", 0),
    ("what steps are listed in the journey plan", 0),

    # ----- agent: general execution -----
    ("deploy the staging service", 1),
    ("create a new connector for salesforce", 1),
    ("run the integration test suite", 1),
    ("refactor the bff streaming handler", 1),
    ("build and push the docker image", 1),
    ("restart the integration hub service", 1),
    ("apply the latest schema changes", 1),
    ("fix the broken sse connection handler", 1),
    ("migrate the memory store to surrealdb", 1),
    ("migrate enterprise memory to surrealdb now", 1),
    ("generate a prd for the new service", 1),
    ("write a script to clean stale sessions", 1),

    # ----- agent: journey → implement (core nudge target) -----
    ("implement the journey", 1),
    ("execute the journey plan", 1),
    ("build what we planned in the journey", 1),
    ("start implementing the journey", 1),
    ("run the journey steps now", 1),
    ("apply the plan from our chat session", 1),
    ("turn this journey into working code", 1),
    ("ship the journey we outlined", 1),
    ("create the workflow from our journey", 1),
    ("implement step one of the onboarding journey", 1),
    ("go ahead and build it from the plan", 1),
    ("make the journey real in the repo", 1),
    ("execute what we outlined in canvas", 1),
    ("implement the onboarding journey we defined", 1),
    ("wire up the integration from the journey plan", 1),
    ("deploy the artifacts for this journey", 1),
    ("generate the services from the journey plan", 1),
    ("start building from the journey", 1),
    ("lets implement this plan now", 1),
    ("materialize the journey in agent mode", 1),
    ("scaffold the project from our journey", 1),
    ("run agent on this journey and implement", 1),
    ("take the journey plan and build it", 1),
    ("implement the staging rollout from our journey", 1),
    ("create connectors per the journey plan", 1),
    ("provision infrastructure for the journey plan", 1),
    ("code up the journey we discussed", 1),
    ("execute the implementation phase of the journey", 1),
    ("build out the journey steps in the codebase", 1),
    ("implement the canvas journey end to end", 1),
    ("roll out what we planned in the journey", 1),
    ("automate the journey steps we listed", 1),
    ("set up the services defined in the journey", 1),
    ("implement the integration hub flow from our plan", 1),
    ("deploy what we designed in the journey chat", 1),
    ("start the build phase for this journey", 1),
    ("execute the plan and create the resources", 1),
    ("implement the hitl workflow from the journey", 1),
    ("build the mcp tools specified in the journey", 1),
]

# ---------------------------------------------------------------------------
# Held-out test set (journey-heavy + a few general cases)
# ---------------------------------------------------------------------------

TEST_DATA: list[tuple[str, int]] = [
    # ask — should NOT nudge when user is already in ask
    ("what is a journey in canvas", 0),
    ("how do journeys relate to plans in r.ai", 0),
    ("explain ask mode for journey planning", 0),
    ("what steps did we capture in the journey", 0),
    ("when is a journey ready to implement conceptually", 0),
    ("how does temporal fit into our journey architecture", 0),

    # agent — should nudge ask→agent when user is in ask mode
    ("implement our journey now", 1),
    ("build the journey we created in chat", 1),
    ("execute the plan from this session", 1),
    ("start implementing from the journey outline", 1),
    ("ship what we planned in the journey", 1),
    ("run the implementation for this journey", 1),
    ("create the workflow from the journey plan", 1),
    ("deploy the journey to staging", 1),
    ("code the onboarding journey we defined", 1),
    ("materialize our canvas journey", 1),

    # general held-out
    ("what is weaviate used for", 0),
    ("migrate the memory store to surrealdb", 1),
    ("enable the new feature flag", 1),
    ("could you walk me through the request lifecycle", 0),
]

# ---------------------------------------------------------------------------
# Nudge scenarios: (message, current_mode, expected_nudge_to)
# expected None = stay silent
# ---------------------------------------------------------------------------

NUDGE_SCENARIOS: list[tuple[str, str, str | None]] = [
    # Primary product flow: user planned in ask, now wants to implement
    ("implement the journey we drafted", "ask", "agent"),
    ("build what we planned in chat", "ask", "agent"),
    ("execute the journey plan now", "ask", "agent"),
    ("start implementing from our journey", "ask", "agent"),
    ("deploy the journey to staging", "ask", "agent"),
    # Stay in ask — informational, no nudge
    ("what is a journey in canvas", "ask", None),
    ("how does a journey map to a plan", "ask", None),
    ("summarize our journey outline", "ask", None),
    # User already in agent — execution messages, no nudge
    ("implement the journey", "agent", None),
    ("run the integration test suite", "agent", None),
    # User in agent but asking — nudge to ask
    ("what is ask mode versus agent mode", "agent", "ask"),
    ("explain how journey planning works", "agent", "ask"),
    ("how do i create a journey in canvas", "agent", "ask"),
]
