import json
import os
import time
from typing import TypedDict

import chromadb
import cv2
import ollama
import requests
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from ultralytics import YOLO

# --- 설정 ---
VLM_MODEL = "qwen2.5vl:7b"
EMBED_MODEL = "bge-m3"
MANUAL_PATH = "safety_manual.md"
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "")


# 1. VLM 구조화 출력 스키마
class TrafficAnalysis(BaseModel):
    is_abnormal: bool = Field(description="사고, 불법 주정차, 극심한 정체 등 이상 징후 여부")
    severity: int = Field(description="위험 등급 (1: 정상, 2: 주의/혼잡, 3: 위험/사고)")
    vehicle_status: str = Field(description="차량 흐름 및 주차 상태 한 줄 요약 (한국어)")
    recommended_action: str = Field(description="관제 요원이 취해야 할 권장 조치 (한국어)")


# 2. LangGraph 상태(State) 정의
class AgentState(TypedDict):
    vehicle_count: int
    image_bytes: bytes
    analysis: dict
    manual_guideline: str
    alert_sent: bool


# 3. ChromaDB 초기화 및 매뉴얼 인덱싱 (bge-m3 사용)
def init_vector_db():
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name="traffic_manual")

    if collection.count() == 0:
        print("[RAG] safety_manual.md를 bge-m3로 임베딩하여 ChromaDB에 저장 중...")
        with open(MANUAL_PATH, "r", encoding="utf-8") as f:
            chunks = [c.strip() for c in f.read().split("\n\n") if c.strip()]

        embeddings = ollama.embed(model=EMBED_MODEL, input=chunks).embeddings
        collection.add(
            ids=[f"rule_{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=embeddings,
        )
        print(f"[RAG] 총 {len(chunks)}개 규정 인덱싱 완료.")
    return collection


VECTOR_COLLECTION = init_vector_db()


# --- LangGraph 노드 정의 ---
def node_analyze_vlm(state: AgentState) -> dict:
    """노드 1: 로컬 VLM으로 프레임 상황 판독"""
    prompt = (
        f"현재 CCTV 화면에서 YOLO 모델이 차량 {state['vehicle_count']}대를 탐지했습니다. "
        "도로 혼잡도, 불법 주정차, 사고 등 이상 징후를 분석하고 지정된 JSON 형식으로 답하세요."
    )
    response = ollama.chat(
        model=VLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [state["image_bytes"]],
            }
        ],
        format=TrafficAnalysis.model_json_schema(),
    )
    parsed = TrafficAnalysis.model_validate_json(response.message.content)
    print(f"[Node 1: VLM] 위험등급={parsed.severity} | {parsed.vehicle_status}")
    return {"analysis": parsed.model_dump()}


def node_retrieve_manual(state: AgentState) -> dict:
    """노드 2: 위험 등급 2 이상일 때 bge-m3로 관련 안전 매뉴얼 검색"""
    query_text = f"{state['analysis']['vehicle_status']} {state['analysis']['recommended_action']}"
    query_emb = ollama.embed(model=EMBED_MODEL, input=query_text).embeddings[0]

    results = VECTOR_COLLECTION.query(query_embeddings=[query_emb], n_results=1)
    guideline = results["documents"][0][0] if results["documents"][0] else "해당 규정 없음"
    print(f"[Node 2: RAG] 매뉴얼 검색 완료:\n  -> {guideline}")
    return {"manual_guideline": guideline}


def node_send_discord(state: AgentState) -> dict:
    """노드 3: Discord Webhook으로 알림 + 스냅샷 이미지 전송"""
    analysis = state["analysis"]
    severity = analysis["severity"]
    color = 0xFF0000 if severity >= 3 else 0xFFA500  # 3: 빨강, 2: 주황

    payload = {
        "embeds": [
            {
                "title": f"🚨 도로 관제 경보 (위험 등급: {severity})",
                "color": color,
                "fields": [
                    {"name": "탐지 차량 수", "value": f"{state['vehicle_count']}대", "inline": True},
                    {"name": "이상 징후", "value": str(analysis["is_abnormal"]), "inline": True},
                    {"name": "상황 분석 (VLM)", "value": analysis["vehicle_status"], "inline": False},
                    {"name": "적용 매뉴얼 (RAG)", "value": state["manual_guideline"], "inline": False},
                ],
                "image": {"url": "attachment://snapshot.jpg"},
            }
        ]
    }

    if not DISCORD_WEBHOOK_URL:
        print("[Node 3: Discord] DISCORD_WEBHOOK_URL 미설정 -> 콘솔 출력으로 대체")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return {"alert_sent": False}

    resp = requests.post(
        DISCORD_WEBHOOK_URL,
        data={"payload_json": json.dumps(payload)},
        files={"file": ("snapshot.jpg", state["image_bytes"], "image/jpeg")},
        timeout=10,
    )
    ok = resp.status_code in (200, 204)
    print(f"[Node 3: Discord] 알림 전송 {'성공' if ok else f'실패 ({resp.status_code})'}")
    return {"alert_sent": ok}


def node_log_normal(state: AgentState) -> dict:
    """정상(위험 등급 1)일 때 알림 생략"""
    print("[Node: Normal] 정상 흐름으로 판단 -> RAG 검색 및 알림 생략")
    return {"manual_guideline": "", "alert_sent": False}


# 조건부 분기 함수
def route_by_severity(state: AgentState) -> str:
    if state["analysis"]["severity"] >= 2:
        return "retrieve_manual"
    return "log_normal"


# 4. LangGraph 워크플로우 조립
def build_agent():
    builder = StateGraph(AgentState)
    builder.add_node("analyze_vlm", node_analyze_vlm)
    builder.add_node("retrieve_manual", node_retrieve_manual)
    builder.add_node("send_discord", node_send_discord)
    builder.add_node("log_normal", node_log_normal)

    builder.add_edge(START, "analyze_vlm")
    builder.add_conditional_edges(
        "analyze_vlm",
        route_by_severity,
        {
            "retrieve_manual": "retrieve_manual",
            "log_normal": "log_normal",
        },
    )
    builder.add_edge("retrieve_manual", "send_discord")
    builder.add_edge("send_discord", END)
    builder.add_edge("log_normal", END)
    return builder.compile()


def main():
    agent = build_agent()
    model = YOLO("yolo11n.pt")
    VEHICLE_CLASSES = [2, 3, 5, 7]
    VEHICLE_THRESHOLD = 3
    COOLDOWN_SEC = 8.0

    cap = cv2.VideoCapture("sample_traffic.mp4")
    if not cap.isOpened():
        print("오류: sample_traffic.mp4 파일을 찾을 수 없습니다.")
        return

    last_run_time = 0.0
    print("2단계 AI 관제 에이전트 시작... (종료: 영상 창 클릭 후 'q' 키)")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, classes=VEHICLE_CLASSES, conf=0.4, verbose=False)
        vehicle_count = len(results[0].boxes)

        annotated = results[0].plot()
        cv2.putText(annotated, f"Vehicles: {vehicle_count}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.imshow("Traffic AI Agent - Step 2", annotated)

        now = time.time()
        if vehicle_count >= VEHICLE_THRESHOLD and (now - last_run_time) >= COOLDOWN_SEC:
            print(f"\n=== [이벤트 트리거] 차량 {vehicle_count}대 탐지 -> LangGraph 실행 ===")
            _, buffer = cv2.imencode(".jpg", annotated)  # 바운딩 박스가 그려진 이미지 전송
            try:
                agent.invoke(
                    {
                        "vehicle_count": vehicle_count,
                        "image_bytes": buffer.tobytes(),
                        "analysis": {},
                        "manual_guideline": "",
                        "alert_sent": False,
                    }
                )
            except Exception as e:
                print(f"[에이전트 실행 오류] {e}")
            last_run_time = time.time()

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
