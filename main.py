from inference import InferencePipeline
from inference.core.interfaces.camera.entities import VideoFrame
import cv2
import supervision as sv
import requests
import json
import threading
import time


# 1. กำหนดค่าพื้นฐาน
# แทนที่ MODEL_ID ด้วย model id ของคุณ
MODEL_ID = "number-detection-btjcg/1" 
API_KEY = "LJN3o14aRYMu7DsrHne9" # ข้อควรระวัง: ไม่ควรเปิดเผย API KEY ให้บุคคลอื่นทราบ

# 2. สร้าง Annotator สำหรับวาดกรอบและป้ายข้อความ (Label)
box_annotator = sv.BoxAnnotator()
# เพิ่ม LabelAnnotator สำหรับจัดการเรื่องตัวหนังสือ
label_annotator = sv.LabelAnnotator(text_scale=0.5, text_padding=10) 

DEVICE_TOKEN = "eAWoUvtkZqt71XLeKfSs" 
TB_HOST = "thingsboard.cloud" 
water_level_int = 0

# --- ตัวแปร Global สำหรับแชร์ข้อมูล ---
current_water_level = 0 
running = True # สำหรับควบคุมการปิดโปรแกรม

# --- กำหนดค่า Telegram ---
TELEGRAM_BOT_TOKEN = "8630756013:AAH65k2lCDVj7NNcUKDULO3vZ6-0yKKVrp0"
TELEGRAM_CHAT_ID = "8515739921"

def send_telegram_message(message: str, bot_token: str, chat_id: str):
    """
    ฟังก์ชันสำหรับส่งข้อความไปยัง Telegram Group หรือ Chat ส่วนตัว
    """
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "HTML"
    }
    
    try:
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            print("Telegram: ส่งการแจ้งเตือนสำเร็จ")
            return True
        else:
            print(f"Telegram Error: {response.text}")
            return False
    except Exception as e:
        print(f"Telegram Connection Error: {e}")
        return False

def thingsboard_loop():
    """ฟังก์ชันนี้จะทำงานแยกเป็นอีก Thread หนึ่ง เพื่อส่ง
    ข้อมูลทุก 10 วินาที"""
    global current_water_level, running
    print("Starting ThingsBoard background sync...")
    
    while running:
        # ส่งค่าปัจจุบันที่ถูกอัปเดตมาจาก on_prediction
        send_water_level_to_thingsboard(water_level_int, DEVICE_TOKEN, TB_HOST)

        if water_level_int >= 2:
            msg = f"<b>🔔 รายงานระดับน้ำ</b>\nระดับน้ำปัจจุบัน: {water_level_int} เมตร\nสถานะ: {'ปกติ' if water_level_int < 2 else '⚠️ ระวังอันตราย'}"
            send_telegram_message(msg, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)
        
        
        # รอ 20 วินาที (ไม่กระทบกับภาพในหน้าจอหลัก)
        time.sleep(20)

def send_water_level_to_thingsboard(water_level: int, access_token: str, host: str = "demo.thingsboard.io"):
    """
    ฟังก์ชันสำหรับส่งค่าระดับน้ำไปยัง ThingsBoard ผ่าน HTTP Protocol
    
    พารามิเตอร์:
    - water_level (int): ระดับน้ำที่ต้องการส่ง (เป็นจำนวนเต็ม)
    - access_token (str): Device Access Token จาก ThingsBoard
    - host (str): URL หรือ IP ของ ThingsBoard (ค่าเริ่มต้นคือเซิร์ฟเวอร์ Demo)
    """
    
    # URL สำหรับส่ง Telemetry ของ ThingsBoard
    url = f"http://{host}/api/v1/{access_token}/telemetry"
    
    # แปลงค่าให้แน่ใจว่าเป็นจำนวนเต็ม
    water_level_int = int(water_level)
    
    # สร้างข้อมูลแบบ JSON
    payload = {
        "water_level": water_level_int
    }
    
    headers = {
        'Content-Type': 'application/json'
    }

    try:
        # ส่งข้อมูลไปยัง ThingsBoard
        response = requests.post(url, headers=headers, data=json.dumps(payload))
        
        # ตรวจสอบผลลัพธ์
        if response.status_code == 200:
            print(f"ส่งข้อมูลสำเร็จ: ระดับน้ำ = {water_level_int}")
            return True
        else:
            print(f"ส่งข้อมูลไม่สำเร็จ (Status Code: {response.status_code})")
            print(f"ข้อความจากเซิร์ฟเวอร์: {response.text}")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"เกิดข้อผิดพลาดในการเชื่อมต่อเครือข่าย: {e}")
        return False



# 3. ฟังก์ชัน Callback ที่จะทำงานทุกครั้งที่ได้ผลการทำนาย
def on_prediction(predictions, video_frame: VideoFrame):
    global DEVICE_TOKEN, TB_HOST, water_level_int
    
    image = video_frame.image.copy()
    detections = sv.Detections.from_inference(predictions)
    labels = []

    # ตรวจสอบว่ามีการตรวจจับวัตถุหรือไม่
    if len(detections) > 0:
        # หา class_id ที่น้อยที่สุดในเฟรมนี้
        # detections.class_id เป็น numpy array สามารถใช้ .min() ได้เลย
        if int(detections.class_id.min()) != 4:
            current_min_id = int(detections.class_id.min())
        
        # กรองเฉพาะ ID ที่เราสนใจ (สมมติ 0-3 คือระดับน้ำ, 4 คือ bar)
        # ถ้าไม่อยากให้ bar (id 4) มาดึงค่าเฉลี่ย ให้เช็กเงื่อนไขเพิ่ม
        water_level_int = current_min_id - 1
        if water_level_int < 0 : 
            water_level_int = 0


        # # ส่งข้อมูลไป ThingsBoard (อาจจะเพิ่มเงื่อนไขส่งทุก 5-10 วินาทีเพื่อไม่ให้ถี่เกินไป)
        # send_water_level_to_thingsboard(water_level_int, DEVICE_TOKEN, TB_HOST)

    
    # วนลูปเพื่อสร้าง Label สำหรับแสดงผลบนหน้าจอ
    for i in range(len(detections)):
        confidence = detections.confidence[i]
        class_id = detections.class_id[i]
        class_name = detections.data.get('class_name', [str(id) for id in detections.class_id])[i]
        
        text = f"{class_name} {confidence:.2f}"
        labels.append(text)

    # --- ส่วนการวาดภาพคงเดิม ---
    annotated_image = box_annotator.annotate(scene=image, detections=detections)
    annotated_image = label_annotator.annotate(
        scene=annotated_image,
        detections=detections,
        labels=labels
    )
    
    cv2.imshow("Roboflow Inference", annotated_image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        pipeline.terminate()
        running = False

# 4. เริ่มต้นการทำงานของ Pipeline
pipeline = InferencePipeline.init(
    model_id=MODEL_ID,
    video_reference=1,           # เลข 0 คือ Webcam เครื่องหลัก
    on_prediction=on_prediction,
    api_key=API_KEY
)

# --- ก่อนจะเริ่ม pipeline.start() ให้เริ่มทำงาน Thread ส่งข้อมูลก่อน ---
tb_thread = threading.Thread(target=thingsboard_loop, daemon=True)
tb_thread.start()

# เริ่มต้นการทำงานของ Pipeline หลัก
try:
    pipeline.start()
    pipeline.join()
except KeyboardInterrupt:
    running = False
    pipeline.terminate()
finally:
    cv2.destroyAllWindows()
