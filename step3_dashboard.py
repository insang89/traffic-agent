import json
import os
import queue
import threading
import time
from datetime import datetime
from typing import TypedDict

import chromadb
import cv2
import ollama
import requests
import streamlit as st
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from ultralytics import YOLO

# --- 페이지 기본 설정 ---
st.set_page_config(page_title="SafeWatch AI 관제 대시보드", page_icon="🚨", layout="wide")

VLM_MODEL = "qwen2.5vl:7b"
EMBED_MODEL = "bge-m3"
MANUAL_PATH = "safety_manual.md"


# 1. VLM 구조화 출력 스키마
class TrafficAnalysis(BaseModel):
    is_abnormal: bool = Field(description="사고, 불법 주정차, 극심한 정체 등 이상 징후 여부")
    severity: int = Field(description="위험 등급 (1: 정상, 2: 주의/혼잡, 3: 위험/사고)")
    vehicle_status: str = Field(description="차량 흐름 및 주차 상태 한 줄 요약 (한국어)")
    recommended_action: str = Field(description="관제 요원이 취해야 할 권장 조치 (한국어)")


class AgentState(TypedDict):
    vehicle_count: int
    image_bytes: bytes
    webhook_url: str
    analysis: dict
    manual_guideline: str
    alert_sent: bool


# 2. 모델 및 벡터 DB 캐싱
@st.cache_resource
def load_yolo():
    return YOLO("yolo11n.pt")


@st.cache_resource
def load_vector_db():
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name="traffic_manual")
    if collection.count() == 0 and os.path.exists(MANUAL_PATH):
        with open(MANUAL_PATH, "r", encoding="utf-8") as f:
            chunks = [c.strip() for c in f.read().split("\n\n") if c.strip()]
        embeddings = ollama.embed(model=EMBED_MODEL, input=chunks).embeddings
        collection.add(
            ids=[f"rule_{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=embeddings,
        )
    return collection


@st.cache_resource
def build_agent():
    collection = load_vector_db()

    def node_analyze_vlm(state: AgentState) -> dict:
        prompt = (
            f"현재 CCTV 화면에서 YOLO 모델이 차량 {state['vehicle_count']}대를 탐지했습니다. "
            "도로 혼잡도, 불법 주정차, 사고 등 이상 징후를 분석하고 지정된 JSON 형식으로 답하세요."
        )
        response = ollama.chat(
            model=VLM_MODEL,
            messages=[{"role": "user", "content": prompt, "images": [state["image_bytes"]]}],
            format=TrafficAnalysis.model_json_schema(),
        )
        parsed = TrafficAnalysis.model_validate_json(response.message.content)
        return {"analysis": parsed.model_dump()}

    def node_retrieve_manual(state: AgentState) -> dict:
        query_text = f"{state['analysis']['vehicle_status']} {state['analysis']['recommended_action']}"
        query_emb = ollama.embed(model=EMBED_MODEL, input=query_text).embeddings[0]
        results = collection.query(query_embeddings=[query_emb], n_results=1)
        guideline = results["documents"][0][0] if results["documents"][0] else "해당 규정 없음"
        return {"manual_guideline": guideline}

    def node_send_discord(state: AgentState) -> dict:
        webhook_url = state.get("webhook_url", "").strip()
        if not webhook_url:
            return {"alert_sent": False}

        analysis = state["analysis"]
        severity = analysis["severity"]
        payload = {
            "embeds": [
                {
                    "title": f"🚨 도로 관제 경보 (위험 등급: {severity})",
                    "color": 0xFF0000 if severity >= 3 else 0xFFA500,
                    "fields": [
                        {"name": "탐지 차량 수", "value": f"{state['vehicle_count']}대", "inline": True},
                        {"name": "상황 분석 (VLM)", "value": analysis["vehicle_status"], "inline": False},
                        {"name": "적용 매뉴얼 (RAG)", "value": state["manual_guideline"], "inline": False},
                    ],
                    "image": {"url": "attachment://snapshot.jpg"},
                }
            ]
        }
        try:
            resp = requests.post(
                webhook_url,
                data={"payload_json": json.dumps(payload)},
                files={"file": ("snapshot.jpg", state["image_bytes"], "image/jpeg")},
                timeout=10,
            )
            return {"alert_sent": resp.status_code in (200, 204)}
        except Exception:
            return {"alert_sent": False}

    def node_log_normal(state: AgentState) -> dict:
        return {"manual_guideline": "정상 흐름 (매뉴얼 검색 생략)", "alert_sent": False}

    def route_by_severity(state: AgentState) -> str:
        return "retrieve_manual" if state["analysis"]["severity"] >= 2 else "log_normal"

    builder = StateGraph(AgentState)
    builder.add_node("analyze_vlm", node_analyze_vlm)
    builder.add_node("retrieve_manual", node_retrieve_manual)
    builder.add_node("send_discord", node_send_discord)
    builder.add_node("log_normal", node_log_normal)

    builder.add_edge(START, "analyze_vlm")
    builder.add_conditional_edges(
        "analyze_vlm",
        route_by_severity,
        {"retrieve_manual": "retrieve_manual", "log_normal": "log_normal"},
    )
    builder.add_edge("retrieve_manual", "send_discord")
    builder.add_edge("send_discord", END)
    builder.add_edge("log_normal", END)
    return builder.compile()


# --- 사이드바 설정 ---
st.sidebar.header("⚙️ 관제 설정")
video_path = st.sidebar.text_input("영상 파일 경로", value="sample_traffic.mp4")
vehicle_threshold = st.sidebar.slider("VLM 트리거 최소 차량 수", 1, 15, 3)
cooldown_sec = st.sidebar.slider("에이전트 호출 쿨다운 (초)", 3, 20, 8)
webhook_url = st.sidebar.text_input(
    "Discord Webhook URL (선택)",
    value=os.getenv("DISCORD_WEBHOOK_URL", ""),
    type="password",
)

run_monitoring = st.sidebar.toggle("▶️ 실시간 관제 시작", value=False)

# --- 메인 레이아웃 ---
st.title("🚨 SafeWatch AI 도로 관제 대시보드")
st.caption("YOLO11 (1차 비전 필터링) → Qwen2.5-VL (상황 판독) → bge-m3 RAG (매뉴얼 검색) → Discord 알림")

col_video, col_logs = st.columns([1.4, 1])

with col_video:
    st.subheader("📹 실시간 CCTV 분석 화면")
    metric_col1, metric_col2 = st.columns(2)
    vehicle_metric = metric_col1.empty()
    status_metric = metric_col2.empty()
    video_placeholder = st.empty()

with col_logs:
    st.subheader("🤖 AI 에이전트 추론 및 대응 로그")
    log_placeholder = st.empty()

if "event_logs" not in st.session_state:
    st.session_state.event_logs = []


def render_logs():
    with log_placeholder.container():
        if not st.session_state.event_logs:
            st.info("아직 트리거된 이벤트가 없습니다. 좌측 사이드바에서 '실시간 관제 시작'을 켜세요.")
            return
        for log in st.session_state.event_logs[:5]:
            sev = log["severity"]
            badge = "🔴 위험" if sev >= 3 else ("🟠 주의" if sev == 2 else "🟢 정상")
            with st.container(border=True):
                st.markdown(f"**{badge} (등급 {sev})** · `{log['time']}` · 차량 {log['vehicles']}대")
                st.write(f"**상황:** {log['status']}")
                st.write(f"**권장 조치:** {log['action']}")
                st.caption(f"📘 적용 매뉴얼: {log['manual']}")
                if log["alert_sent"]:
                    st.success("Discord 경보 발송 완료", icon="✅")


render_logs()

# --- 실시간 관제 루프 ---
if run_monitoring:
    if not os.path.exists(video_path):
        st.error(f"영상 파일을 찾을 수 없습니다: {video_path}")
        st.stop()

    model = load_yolo()
    agent = build_agent()
    cap = cv2.VideoCapture(video_path)

    result_queue: queue.Queue = queue.Queue()
    agent_busy = threading.Event()
    last_trigger_time = 0.0
    VEHICLE_CLASSES = [2, 3, 5, 7]

    def run_agent_async(v_count: int, img_bytes: bytes, url: str):
        try:
            res = agent.invoke(
                {
                    "vehicle_count": v_count,
                    "image_bytes": img_bytes,
                    "webhook_url": url,
                    "analysis": {},
                    "manual_guideline": "",
                    "alert_sent": False,
                }
            )
            result_queue.put(
                {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "vehicles": v_count,
                    "severity": res["analysis"]["severity"],
                    "status": res["analysis"]["vehicle_status"],
                    "action": res["analysis"]["recommended_action"],
                    "manual": res["manual_guideline"],
                    "alert_sent": res["alert_sent"],
                }
            )
        except Exception as e:
            result_queue.put(
                {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "vehicles": v_count,
                    "severity": 1,
                    "status": f"에이전트 오류: {e}",
                    "action": "Ollama 실행 상태를 확인하세요.",
                    "manual": "-",
                    "alert_sent": False,
                }
            )
        finally:
            agent_busy.clear()

    while cap.isOpened() and run_monitoring:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        results = model.predict(frame, classes=VEHICLE_CLASSES, conf=0.4, verbose=False)
        vehicle_count = len(results[0].boxes)
        annotated_bgr = results[0].plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        vehicle_metric.metric("현재 탐지 차량", f"{vehicle_count} 대")
        status_metric.metric("에이전트 상태", "🧠 VLM 분석 중..." if agent_busy.is_set() else "🟢 대기 중")
        video_placeholder.image(annotated_rgb, channels="RGB", use_container_width=True)

        now = time.time()
        if (
            vehicle_count >= vehicle_threshold
            and not agent_busy.is_set()
            and (now - last_trigger_time) >= cooldown_sec
        ):
            agent_busy.set()
            last_trigger_time = now
            _, buf = cv2.imencode(".jpg", annotated_bgr)
            threading.Thread(
                target=run_agent_async,
                args=(vehicle_count, buf.tobytes(), webhook_url),
                daemon=True,
            ).start()

        if not result_queue.empty():
            new_log = result_queue.get_nowait()
            st.session_state.event_logs.insert(0, new_log)
            render_logs()

        time.sleep(0.03)

    cap.release()
