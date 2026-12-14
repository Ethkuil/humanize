"""One flow turn's effort, from validation to the worker taking the turn."""

from __future__ import annotations

import asyncio
import threading
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pydantic
import pytest

from hmz.flows import (
    Agent,
    EnvDriverKind,
    ForkAgentMixin,
    Outworlder,
    Permission,
    UnsupportedOperation,
    UserPromptSubmitHookParams,
    UserPromptSubmitHookResult,
    flow,
)
from hmz.runtime.flowing import harnesses
from hmz.runtime.flowing.fakes import FakeAgentDriver, FakeOutworlder, run_fake
from hmz.runtime.flowing.specs import parse_agents
from hmz.runtime.flowing.spi import HookTable, Placement, TurnRequest
from tests.integration.doubles_core import AGENT, install, started

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from hmz.coganchor.agents import Event


class _Coder(Agent, ForkAgentMixin): ...


class _Answer(pydantic.BaseModel):
    done: bool


async def test_effort_is_checked_before_open_or_advancing_a_fork() -> None:
    driver = FakeAgentDriver("claude", effort="low", reply=["ok", {"done": True}])

    submitted: list[str] = []

    async def record(params: UserPromptSubmitHookParams) -> UserPromptSubmitHookResult:
        submitted.append(params.prompt)
        return UserPromptSubmitHookResult()

    @flow
    async def work(task: str, coder: _Coder) -> bool:
        coder.on_user_prompt_submit(record)
        session = await coder.spawn()
        invalid: Any = 42
        with pytest.raises(TypeError, match=r"^coder: effort"):
            await coder.run(task, session=session, effort=invalid)
        assert not driver.sessions

        await coder.run(task, session=session, effort="auto")
        child = await coder.fork(session)
        with pytest.raises(
            ValueError, match=r"^coder: claude .*'bogus'.*expected one of"
        ):
            await coder.run("bad", session=session, env=invalid, effort="bogus")
        answer = await coder.run(
            task, session=child, effort="high", output_schema=_Answer
        )
        assert coder.effort == "low"
        return answer.done

    assert await run_fake(work, "go", agents={"coder": driver})
    assert submitted == ["go", "go"]
    parent, branch = driver.sessions
    assert [r.effort for r in parent.requests] == ["auto"]
    assert [r.effort for r in branch.requests] == ["high"]


async def test_unsupported_roles_accept_only_inherited_effort() -> None:
    @flow
    async def ask(task: str, agent: Agent, human: Outworlder) -> None:
        async def check(role: Agent) -> None:
            session = await role.spawn()
            invalid: Any = False
            with pytest.raises(TypeError, match="effort"):
                await role.run(task, session=session, effort=invalid)
            with pytest.raises(UnsupportedOperation, match="effort"):
                await role.run(task, session=session, effort="auto")
            await role.run("ok", session=session, effort="")

        await check(agent)
        await check(human)

    driver, person = FakeAgentDriver("acp"), FakeOutworlder(reply="yes")
    await run_fake(ask, agents={"agent": driver}, outworlder=person)
    assert driver.prompts == person.asked == ["ok"]


async def test_cancelled_worker_cannot_restore_over_the_next_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(harnesses, "_DRAIN", 0)
    project = install(tmp_path, monkeypatch)
    driver = harnesses.open_agent(parse_agents([f"coder={AGENT}:low"])[0])
    session = await driver.open(
        Placement(EnvDriverKind.LOCAL, "", PurePosixPath(project)),
        permission=Permission(preset="danger-full-access"),
        skills=(),
        hooks=HookTable(),
    )
    # Hold the worker inside stream past cancellation until its successor arrives.
    blocked, queued = threading.Event(), threading.Event()
    stream = session.coganchor.stream

    def entering(prompt: str, **kwargs: Any) -> Iterator[Event]:
        if prompt == "next":
            queued.set()
        for event in stream(prompt, **kwargs):
            if prompt == "old" and event.kind == "result":
                blocked.set()
                assert queued.wait(30)
            yield event

    monkeypatch.setattr(session.coganchor, "stream", entering)
    sink = Mock()
    try:
        old = asyncio.create_task(session.turn(TurnRequest("old", effort="high"), sink))
        assert await asyncio.to_thread(blocked.wait, 30)
        old.cancel()
        with pytest.raises(asyncio.CancelledError):
            await old
        assert session.coganchor.effort == "high"
        await session.turn(TurnRequest("next", effort="max"), sink)
        await session.turn(TurnRequest("inherit"), sink)
    finally:
        queued.set()
        await session.close()

    calls = [start["argv"] for start in started(tmp_path)]
    assert [args[args.index("--effort") + 1] for args in calls] == [
        "high",
        "max",
        "low",
    ]
