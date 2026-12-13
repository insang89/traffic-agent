import time
import cv2
import ollama
from pydantic import BaseModel, Field
from ultralytics import YOLO

class TrafficAnalysis(BaseModel):
    is_abnormal: bool = Field(description="사고, 불법 주정차, 극심한 정체 등 이상 징후 여부")
    severity: int = Field(description="위험 등급 (1: 정상, 2: 주의/혼잡, 3: 위험/사고)")
    vehicle_status: str = Field(description="차량 흐름 및 주차 상태 한 줄 요약 (한국어)")
    recommended_action: str = Field(description="관제 요원이 취해야 할 권장 조치 (한국어)")

def analyze_frame_with_vlm(frame, vehicle_count: int) -> TrafficAnalysis:
    _, buffer = cv2.imencode(".jpg", frame)
    image_bytes = buffer.tobytes()

    prompt = (
        f"현재 CCTV 화면에서 YOLO 모델이 차량 {vehicle_count}대를 탐지했습니다. "
        "도로 혼잡도, 불법 주정차, 사고 등 이상 징후를 분석하고 지정된 JSON 형식으로 답하세요."
    )

    response = ollama.chat(
        model="qwen2.5vl:7b",
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [image_bytes],
            }
        ],
        format=TrafficAnalysis.model_json_schema(),
    )
    return TrafficAnalysis.model_validate_json(response.message.content)

def main():
    model = YOLO("yolo11n.pt")
    VEHICLE_CLASSES = [2, 3, 5, 7]
    VEHICLE_THRESHOLD = 3
    COOLDOWN_SEC = 5.0

    cap = cv2.VideoCapture("sample_traffic.mp4")
    if not cap.isOpened():
        print("오류: sample_traffic.mp4 파일을 찾을 수 없습니다.")
        return

    last_vlm_time = 0.0
    print("관제 파이프라인 시작... (종료: 영상 창 클릭 후 'q' 키)")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, classes=VEHICLE_CLASSES, conf=0.4, verbose=False)
        vehicle_count = len(results[0].boxes)

        annotated_frame = results[0].plot()
        cv2.putText(
            annotated_frame,
            f"Vehicles: {vehicle_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Traffic Surveillance - YOLO11", annotated_frame)

        now = time.time()
        if vehicle_count >= VEHICLE_THRESHOLD and (now - last_vlm_time) >= COOLDOWN_SEC:
            print(f"\n[트리거 발생] 차량 {vehicle_count}대 탐지 -> 로컬 VLM 정밀 분석 중...")
            try:
                analysis = analyze_frame_with_vlm(frame, vehicle_count)
                print("[VLM JSON 판독 결과]")
                print(analysis.model_dump_json(indent=2))
            except Exception as e:
                print(f"[VLM 호출 오류] {e}")
            last_vlm_time = time.time()

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
