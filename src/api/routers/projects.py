"""/projects: a project's goal, tasks and decisions. The same service the coding tools use through MCP."""
from typing import Literal, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.api.db import get_db
from src.api.routers.adapter import service_errors
from src.services import projects

router = APIRouter(prefix="/projects", tags=["projects"])


class NewProject(BaseModel):
    name: str
    folder: Optional[str] = None     # none: a project of chats only. As the server sees it: a server in Docker sees only the folders shared with it


class Changes(BaseModel):
    name: Optional[str] = None
    kept_apart: Optional[bool] = None    # true: only the project's own chats use what is in it
    keep_sessions: Optional[bool] = None    # false: what is said to coding agents in its folder is not kept


class Goal(BaseModel):
    goal: str


class Task(BaseModel):
    title: str
    status: Literal["pending", "active"] = "pending"


class TaskStatus(BaseModel):
    status: Literal["pending", "active", "done", "dropped"]


class NewDecision(BaseModel):
    decision: str
    why: str = ""
    kind: Literal["decision", "constraint", "incident"] = "decision"
    files: list[str] = []


@router.get("")
def list_projects(db: Session = Depends(get_db)):
    with service_errors():
        return projects.list_projects(db)


@router.post("")
def add_project(body: NewProject, db: Session = Depends(get_db)):
    with service_errors():
        return projects.register_project(db, body.name, body.folder)


@router.get("/{project}")
def status(project: str, db: Session = Depends(get_db)):
    with service_errors():
        return projects.project_status(db, project)


@router.put("/{project}")
def change(project: str, body: Changes, db: Session = Depends(get_db)):
    with service_errors():
        return projects.change_project(db, project, name=body.name, kept_apart=body.kept_apart, keep_sessions=body.keep_sessions)


@router.delete("/{project}")
def remove(project: str, dry_run: bool = False, db: Session = Depends(get_db)):
    with service_errors():
        return projects.remove_project(db, project, dry_run)


@router.put("/{project}/goal")
def set_goal(project: str, body: Goal, db: Session = Depends(get_db)):
    with service_errors():
        return projects.set_goal(db, project, body.goal)


@router.get("/{project}/tasks")
def tasks(project: str, status: Optional[str] = None, db: Session = Depends(get_db)):
    with service_errors():
        return projects.task_list(db, project, status)


@router.post("/{project}/tasks")
def add_task(project: str, body: Task, db: Session = Depends(get_db)):
    with service_errors():
        return projects.task_add(db, project, body.title, body.status)


@router.put("/{project}/tasks/{task_id}")
def set_task(project: str, task_id: str, body: TaskStatus, db: Session = Depends(get_db)):
    with service_errors():
        return projects.task_set_status(db, task_id, body.status, project)


@router.get("/{project}/decisions")
def decisions(project: str, kind: Optional[str] = None, include_replaced: bool = False, limit: int = 25, db: Session = Depends(get_db)):
    with service_errors():
        return projects.decisions_list(db, project, kind, include_replaced, max(1, min(limit, 200)))


@router.post("/{project}/decisions")
def add_decision(project: str, body: NewDecision, db: Session = Depends(get_db)):
    with service_errors():
        return projects.decision_add(db, project, body.decision, body.why, body.kind, body.files)
