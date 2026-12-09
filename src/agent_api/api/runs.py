"""Run history endpoints."""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from agent_api.auth import get_owner
from agent_api.dependencies import Resources, get_resources
from agent_api.storage.runs import RunPage, StoredRun

router = APIRouter(prefix="/runs", tags=["runs"])


@router.get("")
async def list_runs(
    owner: Annotated[str, Depends(get_owner)],
    resources: Annotated[Resources, Depends(get_resources)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> RunPage:
    """Past runs, newest first (without their steps)."""
    return await asyncio.to_thread(resources.runs.list, owner, limit, offset)


@router.get("/{run_id}")
async def get_run(
    run_id: str,
    owner: Annotated[str, Depends(get_owner)],
    resources: Annotated[Resources, Depends(get_resources)],
) -> StoredRun:
    """One run with its full step trace."""
    run = await asyncio.to_thread(resources.runs.get, owner, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run
