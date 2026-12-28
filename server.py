
import os
import uuid
import time
import secrets

from threading import Lock
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from typing import Optional


# ==========================================
# 1. 서버 초기 설정
# ==========================================

app = FastAPI(
    title="LLM API Gateway",
    description="Local LLM Relay Server",
    version="1.0.0"
)

API_KEY = os.environ["API_KEY"]

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False
)

tasks = {}
task_lock = Lock()

MAX_TASKS = 100
TASK_TTL = 3600
LEASE_SECONDS = 300


# ==========================================
# 2. API Key 인증
# ==========================================

def verify_api_key(
    key: Optional[str] = Depends(api_key_header)
):
    if not key or not secrets.compare_digest(
        key, API_KEY
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid API Key"
        )


# ==========================================
# 3. 데이터 모델
# ==========================================

class TaskRequest(BaseModel):

    prompt: str = Field(
        min_length=1,
        max_length=32000
    )

    model: str = "qwen3:4b"

    system_prompt: str = Field(
        default="너는 유용한 AI Assistant이다.",
        max_length=8000
    )

class TaskResult(BaseModel):
    claim_token: str
    response: Optional[str] = Field(
        default=None,
        max_length=100000
    )
    error: Optional[str] = Field(
        default=None,
        max_length=2000
    )


# ==========================================
# 4. 만료 작업 정리
# ==========================================

def cleanup_tasks():
    now = time.time()

    for task_id, task in list(tasks.items()):

        if now - task["created_at"] > TASK_TTL:
            del tasks[task_id]

        elif (
            task["status"] == "processing"
            and now - task["claimed_at"] > LEASE_SECONDS
        ):
            task["status"] = "pending"
            task["claim_token"] = None
            task["claimed_at"] = None


# ==========================================
# 5. 서버 상태 확인
# ==========================================

@app.get("/")
def root():
    return {
        "service": "LLM API Gateway",
        "status": "running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


# ==========================================
# 6. 개인 PC: LLM 작업 요청 등록
# ==========================================

@app.post(
    "/tasks",
    dependencies=[Depends(verify_api_key)]
)
def create_task(request: TaskRequest):

    with task_lock:
        cleanup_tasks()

        if len(tasks) >= MAX_TASKS:
            raise HTTPException(
                status_code=503,
                detail="Task queue is full"
            )

        task_id = str(uuid.uuid4())

        tasks[task_id] = {
            "task_id": task_id,
            "model": request.model,
            "prompt": request.prompt,
            "system_prompt": request.system_prompt,
            "status": "pending",
            "response": None,
            "error": None,
            "created_at": time.time(),
            "claimed_at": None,
            "claim_token": None
        }

        return {
            "task_id": task_id,
            "status": "pending"
        }


# ==========================================
# 7. 연구실 PC: 대기 중인 작업 가져오기
# ==========================================

@app.post(
    "/tasks/claim",
    dependencies=[Depends(verify_api_key)]
)
@app.post(
    "/tasks/claim",
    dependencies=[Depends(verify_api_key)]
)
def claim_task():

    with task_lock:
        cleanup_tasks()

        for task in tasks.values():

            if task["status"] == "pending":

                task["status"] = "processing"
                task["claimed_at"] = time.time()
                task["claim_token"] = (
                    secrets.token_urlsafe(32)
                )

                return {
                    "task_id": task["task_id"],
                    "model": task["model"],
                    "prompt": task["prompt"],
                    "system_prompt": task["system_prompt"],
                    "claim_token": task["claim_token"]
                }

        return {"task_id": None}


# ==========================================
# 8. 연구실 PC: LLM 추론 결과 등록
# ==========================================

@app.post(
    "/tasks/{task_id}/result",
    dependencies=[Depends(verify_api_key)]
)
def submit_result(
    task_id: str,
    result: TaskResult
):

    with task_lock:
        cleanup_tasks()

        if task_id not in tasks:
            raise HTTPException(
                status_code=404,
                detail="Task not found"
            )

        task = tasks[task_id]

        if (
            task["status"] != "processing"
            or task["claim_token"] != result.claim_token
        ):
            raise HTTPException(
                status_code=409,
                detail="Invalid or expired task claim"
            )

        if result.error is not None:
            task["status"] = "failed"
            task["error"] = result.error

        elif result.response is not None:
            task["status"] = "completed"
            task["response"] = result.response

        else:
            raise HTTPException(
                status_code=400,
                detail="Response or error is required"
            )

        task["claim_token"] = None

        return {
            "task_id": task_id,
            "status": task["status"]
        }


# ==========================================
# 9. 개인 PC: 작업 상태 및 결과 조회
# ==========================================

@app.get(
    "/tasks/{task_id}",
    dependencies=[Depends(verify_api_key)]
)
def get_task(task_id: str):

    with task_lock:
        cleanup_tasks()

        if task_id not in tasks:
            raise HTTPException(
                status_code=404,
                detail="Task not found"
            )

        task = tasks[task_id]

        return {
            "task_id": task_id,
            "status": task["status"],
            "response": task["response"],
            "error": task["error"]
        }


# ==========================================
# 10. 완료 작업 삭제
# ==========================================

@app.delete(
    "/tasks/{task_id}",
    dependencies=[Depends(verify_api_key)]
)
def delete_task(task_id: str):

    with task_lock:
        if task_id not in tasks:
            raise HTTPException(
                status_code=404,
                detail="Task not found"
            )

        if tasks[task_id]["status"] not in (
            "completed", "failed"
        ):
            raise HTTPException(
                status_code=409,
                detail="Task is not finished"
            )

        del tasks[task_id]

        return {
            "task_id": task_id,
            "status": "deleted"
        }
