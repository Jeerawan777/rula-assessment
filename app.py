import os, math, tempfile, urllib.request, base64
import cv2
import mediapipe as mp
import streamlit as st
import pandas as pd
import altair as alt

MODEL = "pose_landmarker_full.task"
URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_full/float16/latest/pose_landmarker_full.task")

def rows(s):
    return [[int(c) for c in r] for r in s.split()]

# ตาราง A: แขนบน -> แขนล่าง -> (ข้อมือ 1-4 x การบิด 1-2)
A = [rows(x) for x in (
    "12222333 22223333 23333344", "23333444 33333444 34444455",
    "33444455 34444455 44444555", "44444555 44444555 44455566",
    "55555667 56666777 66677778", "77777889 88888999 99999999")]
# ตาราง B: คอ -> (ลำตัว 1-6 x ขา 1-2)
B = rows("132334556677 232345556777 333445566777 "
         "555667777788 777778888888 888888899999")
C = rows("1233455 2234455 3334456 3334566 4445677 4456677 5566777 5567777")

def from_vertical(a, b, facing):
    """มุมของเส้น a->b เทียบแนวดิ่ง (บวก = เอนไปข้างหน้า)"""
    return math.degrees(math.atan2((b[0] - a[0]) * facing, a[1] - b[1]))

def between(u, v):
    d = math.hypot(*u) * math.hypot(*v) or 1
    return math.degrees(math.acos(max(-1, min(1, (u[0]*v[0] + u[1]*v[1]) / d))))

def vec(a, b):
    return (b[0] - a[0], b[1] - a[1])

def assess(p, side, o):
    s = 0 if side == "ซ้าย" else 1
    ear, sh, el, wr, ix, hip = (p[i + s] for i in (7, 11, 13, 15, 19, 23))
    facing = 1 if p[0][0] >= (p[7][0] + p[8][0]) / 2 else -1

    trunk = from_vertical(hip, sh, facing)
    neck = from_vertical(sh, ear, facing) - trunk
    arm = math.degrees(math.atan2((el[0]-sh[0]) * facing, el[1]-sh[1])) + trunk
    elbow = between(vec(sh, el), vec(el, wr))
    wrist = between(vec(el, wr), vec(wr, ix))

    ua = 1 if -20 <= arm <= 20 else 2 if arm <= 45 else 3 if arm <= 90 else 4
    ua = max(1, min(6, ua + o["ua"]))
    la = (1 if 60 <= elbow <= 100 else 2) + o["la"]
    wt = (1 if wrist < 5 else 2 if wrist <= 15 else 3) + o["wd"]
    nk = (4 if neck < -5 else 1 if neck <= 10 else 2 if neck <= 20 else 3) + o["nk"]
    a_trunk = abs(trunk)
    tk = 1 if a_trunk <= 5 else 2 if trunk < 0 or trunk <= 20 else 3 if trunk <= 60 else 4
    tk = min(6, tk + o["tk"])
    nk = min(6, nk)

    sa = A[ua-1][la-1][(wt-1)*2 + o["twist"]-1]
    sb = B[nk-1][(tk-1)*2 + o["legs"]-1]
    c = sa + o["muscle"] + o["force"]
    d = sb + o["muscle"] + o["force"]
    total = C[min(c, 8)-1][min(d, 7)-1]
    return {"total": total, "แขนส่วนบน": ua, "แขนส่วนล่าง": la,
            "ข้อมือ": wt, "คอ": nk, "ลำตัว": tk}

ADVICE = {
    "แขนส่วนบน": (3, "ปรับความสูงงานให้ข้อศอกอยู่ใกล้ลำตัว ลดการยกแขนหรือเอื้อม และเพิ่มที่รองแขน"),
    "แขนส่วนล่าง": (2, "จัดระดับโต๊ะหรือเครื่องมือให้ข้อศอกงอประมาณ 60–100 องศา"),
    "ข้อมือ": (3, "ใช้เครื่องมือด้ามจับที่ทำให้ข้อมือตรง และปรับมุมชิ้นงาน"),
    "คอ": (3, "ยกจอหรือชิ้นงานขึ้นใกล้ระดับสายตา ลดการก้มหรือเงยคอ"),
    "ลำตัว": (3, "ยกพื้นผิวงานให้สูงขึ้น วางของใกล้ตัว และใช้เก้าอี้ที่มีพนักพิง"),
}

# คำแนะนำเฉพาะงาน เรียงเป็น: แขนส่วนบน | ข้อมือ | คอ | ลำตัว (แขนส่วนล่างใช้คำแนะนำทั่วไป)
PARTS = ("แขนส่วนบน", "ข้อมือ", "คอ", "ลำตัว")
RAW = """
# สำนักงาน
งานคอมพิวเตอร์|วางเมาส์ชิดคีย์บอร์ดและใช้ที่พักแขน|ให้คีย์บอร์ดแบนราบ ข้อมือตรง|ปรับขอบบนจอให้อยู่ระดับสายตา|นั่งชิดพนักพิง หนุนหลังส่วนล่าง วางเท้าเต็มพื้น
คีย์ข้อมูล|วางคีย์บอร์ดใกล้ตัว ปล่อยไหล่สบาย|ใช้คีย์ลัด พักมือสั้น ๆ เป็นระยะ|ใช้ที่หนีบเอกสารข้างจอระดับเดียวกัน|หันเก้าอี้และจอมาด้านหน้าตรง ไม่บิดตัว
คอลเซ็นเตอร์|พักแขนบนที่รองแขนระหว่างสนทนา|วางเมาส์ให้ข้อมือตรง|ใช้ชุดหูฟัง ไม่หนีบโทรศัพท์ด้วยคอและไหล่|สลับนั่งกับยืน และลุกขยับระหว่างสาย
# อุตสาหกรรม
ประกอบชิ้นส่วนอิเล็กทรอนิกส์|วางกล่องชิ้นส่วนด้านหน้าในระยะศอก มีที่รองแขน|ใช้คีมหรือไขควงด้ามที่ทำให้ข้อมือตรง|ใช้จิ๊กเอียงชิ้นงานและแว่นขยายตั้งโต๊ะ|ปรับโต๊ะและเก้าอี้ให้ทำงานได้โดยหลังตรง
บรรจุสินค้า|วางกล่องและวัสดุให้ต่ำกว่าระดับไหล่|ใช้ที่จ่ายเทปหรือเครื่องมือช่วยปิดกล่อง|เอียงโต๊ะบรรจุให้เห็นในกล่องโดยไม่ก้มมาก|ใช้โต๊ะปรับระดับ หันทั้งตัวแทนการบิด
ตรวจสอบคุณภาพ (QC)|นำชิ้นงานเข้าใกล้ตัว ไม่เอื้อมตรวจ|ใช้แท่นหมุนชิ้นงานแทนการพลิกด้วยมือ|วางชิ้นงานเอียงเข้าหาสายตา เพิ่มแสงและแว่นขยาย|ปรับความสูงจุดตรวจ สลับนั่งและยืน
# หัตถกรรมและสิ่งทอ
เย็บผ้า|มีโต๊ะต่อรองรับผ้าและแขน|ใช้กรรไกรสปริง จับผ้าโดยข้อมือตรง|เอียงจักรเข้าหาตัว ใช้ไฟส่องที่เข็ม|ใช้เก้าอี้ปรับระดับมีพนักพิง
ทอผ้า|ปรับที่นั่งให้ส่งกระสวยได้โดยไม่ยกไหล่|สลับมือและพักข้อมือเป็นรอบ|ปรับระดับกี่ให้มองแนวทอโดยก้มน้อย|มีที่นั่งหนุนหลังและที่วางเท้า
จักสาน|ยกชิ้นงานบนแท่นระดับข้อศอก|แช่วัสดุให้อ่อนตัวเพื่อลดแรงดึง|ใช้แท่นเอียงและหมุนชิ้นงานได้|นั่งเก้าอี้มีพนักพิงแทนนั่งพื้น
แกะสลัก|ยึดชิ้นงานกับแท่น พักศอกบนโต๊ะ|ลับคมเครื่องมือและใช้ด้ามจับหนา|เอียงแท่นงานเข้าหาสายตา|ปรับแท่นให้สูงพอ ไม่โน้มตัว
# สาธารณสุขและการเรียนคลินิก
ขูดหินปูน|ให้ศอกชิดลำตัว ปรับเก้าอี้คนไข้ให้ปากอยู่ระดับศอก|จับเครื่องมือด้ามใหญ่เบา ๆ มีจุดพักนิ้ว|ใช้แว่นขยาย (loupe) พร้อมไฟ|ปรับตำแหน่งนั่งรอบคนไข้แทนการเอี้ยวตัว
อุดฟัน|วางถาดเครื่องมือในระยะศอก ไม่กางแขน|ให้ข้อมืออยู่แนวเดียวกับแขน ใช้กระจกช่วยมอง|ปรับศีรษะคนไข้แทนการก้มคอ|นั่งชิดคนไข้ หลังตรง สะโพกสูงกว่าเข่าเล็กน้อย
ฝึกกับหุ่นจำลอง|ปรับความสูงหุ่นให้ศอกชิดตัว|ฝึกจับเครื่องมือโดยข้อมือตรง|ปรับมุมหัวหุ่นและใช้กระจก ไม่เอียงคอตาม|ตั้งเก้าอี้และหุ่นให้ถูกก่อนเริ่มฝึก
ส่องกล้องจุลทรรศน์|วางแขนบนที่รอง ศอกใกล้ตัว|ใช้ที่รองข้อมือขณะหมุนปุ่มปรับ|ยกกล้องหรือใช้เลนส์ตาปรับมุมได้|เลื่อนเก้าอี้ชิดโต๊ะ มีที่วางเท้า
ปิเปต|วางหลอดและภาชนะทิ้งทิปให้เตี้ยและใกล้ตัว|ใช้ปิเปตน้ำหนักเบาหรือไฟฟ้า สลับมือ|ยกชิ้นงานให้มองได้โดยไม่ก้ม|นั่งชิดโต๊ะ ไม่โน้มตัวเข้าตู้
เจาะเลือด|ปรับที่รองแขนคนไข้ให้อยู่ระดับศอกผู้เจาะ|จัดแขนคนไข้ให้แทงเข็มได้โดยข้อมือตรง|เพิ่มแสง ลดการก้มหาเส้น|นั่งหรือปรับเตียงแทนการก้มหลัง
# วิศวกรรมและอาชีวะ
บัดกรี|ใช้ที่รองแขนและตัวยึดแผงวงจร|ใช้หัวแร้งด้ามที่เข้ากับแนวงาน|ใช้ขาตั้งเอียงแผงและแว่นขยาย พร้อมดูดควัน|นั่งชิดโต๊ะ ปรับเก้าอี้ให้พอดี
ประกอบวงจร|จัดอุปกรณ์ใช้บ่อยไว้ในระยะศอก|ใช้คีมปลายงอและแหนบจับ|ใช้แท่นเอียงและไฟเฉพาะจุด|มีพนักพิงและที่วางเท้า
งานกลึง|จัดเครื่องมือไว้ระหว่างเอวถึงอก|ใช้ประแจและด้ามจับขนาดพอดีมือ|ยืนตำแหน่งที่เห็นชิ้นงานโดยไม่ชะโงก และสวมแว่นนิรภัย|ใช้แท่นยืนให้พอดีกับเครื่อง โดยไม่ถอดการ์ดป้องกัน
# สถาปัตย์และศิลปะ
เขียนแบบ|พักท่อนแขนบนโต๊ะเขียน|จับดินสอเบา ๆ สลับกับใช้เครื่องมือช่วย|ใช้โต๊ะเอียง|ปรับเก้าอี้สูง มีที่วางเท้า
ตัดโมเดล|หมุนแผ่นรองตัดแทนการกางแขน|ใช้คัตเตอร์คม ด้ามจับถนัด ลดแรงกด|ใช้ไฟส่องและแท่นยกชิ้นงานตอนประกอบ|ยืนตัดที่โต๊ะสูงระดับเอว
วาดภาพ|ปรับขาตั้งให้จุดวาดอยู่ระดับอกถึงไหล่|ใช้พู่กันด้ามยาว ข้อมือผ่อนคลาย|ตั้งผ้าใบให้จุดวาดอยู่ใกล้ระดับตา|เลื่อนผ้าใบแทนการก้ม
งานปั้น|ใช้แท่นหมุนปรับระดับ|ทำดินให้นุ่ม ใช้เครื่องมือช่วยออกแรง|ยกชิ้นงานให้ใกล้ระดับสายตา|สลับนั่งและยืน ไม่ค้อมหลัง
# คหกรรมและบริการ
เตรียมอาหาร|ใช้เขียงและโต๊ะต่ำกว่าศอกเล็กน้อย|ใช้มีดคมและด้ามจับถนัด|วางสูตรและวัตถุดิบใกล้ระดับสายตา|ยืนชิดโต๊ะ พักเท้าสลับข้าง
แกะสลักผักผลไม้|พักศอกบนโต๊ะ|ใช้มีดแกะคม จับโดยไม่งอข้อมือ|วางชิ้นงานบนแท่นยก|นั่งเก้าอี้มีพนักพิง
แคชเชียร์|วางเครื่องสแกนและลิ้นชักในระยะศอก|ใช้เครื่องสแกนมือถือกับของหนัก|ปรับจอให้อยู่ระดับสายตา|ใช้เก้าอี้พิงยืน หันทั้งตัวตามสายพาน
ช่างเสริมสวย|ปรับเก้าอี้ลูกค้าให้ศีรษะอยู่ระดับที่ไม่ต้องยกแขน|ใช้กรรไกรด้ามเฉียง ไดร์น้ำหนักเบา|หมุนเก้าอี้ลูกค้าแทนการเอียงคอ|ใช้เก้าอี้ล้อเลื่อนปรับระดับ
ช่างทำเล็บ|ใช้หมอนรองแขนทั้งช่างและลูกค้า|จับอุปกรณ์เบา ๆ ให้ข้อมือตรง|ใช้โคมขยายและยกมือลูกค้าขึ้น|นั่งชิดโต๊ะ มีพนักพิง
# งานฝีมือละเอียด
ซ่อมนาฬิกา|ใช้โต๊ะสูงระดับอกล่าง พักแขนได้|ใช้แหนบและไขควงด้ามหมุนได้|ใช้กล้องขยายปรับมุม|นั่งชิดโต๊ะ หลังมีที่พิง
ซ่อมโทรศัพท์|พักศอกบนโต๊ะ จัดอะไหล่ใกล้ตัว|ใช้ไขควงไฟฟ้าขนาดเล็ก|ใช้กล้องจุลทรรศน์แบบมีจอหรือแท่นเอียง|ปรับความสูงเก้าอี้ให้พอดี
เจียระไนอัญมณี|มีที่รองแขนข้างจานเจียระไน|ใช้ที่จับพลอยช่วยตั้งมุม|ใช้แว่นขยายระยะทำงานยาว|ปรับแท่นเครื่องให้ไม่โน้มตัว
# ดนตรี
นักดนตรี|ปรับสายสะพายหรือที่รองเครื่อง และพักแขนระหว่างซ้อม|ลดแรงกดเกินจำเป็น พักเป็นรอบระหว่างซ้อม|ตั้งขาโน้ตระดับสายตา|ปรับเก้าอี้ให้นั่งหลังตรง สะโพกสูงกว่าเข่าเล็กน้อย
"""
JOBS = {}
for line in RAW.strip().splitlines():
    if line.startswith("#"):
        group = JOBS.setdefault(line[2:], {})
    else:
        name, *tips_ = line.split("|")
        group[name] = dict(zip(PARTS, tips_))
JOBS["อื่น ๆ"] = {"งานอื่น ๆ": {}}

def level(score):
    if score <= 2: return "ไม่เสี่ยง (ยอมรับได้)", "#1b7f5b"
    if score <= 4: return "เสี่ยงต่ำ ควรศึกษาเพิ่มเติม", "#946200"
    if score <= 6: return "เสี่ยงสูง ควรปรับปรุงเร็ว ๆ นี้", "#c2530a"
    return "เสี่ยงสูงมาก ต้องปรับปรุงทันที", "#b3261e"

@st.cache_resource
def model_path():
    if not os.path.exists(MODEL):
        urllib.request.urlretrieve(URL, MODEL)
    return MODEL

def analyze(path, side, options, bar):
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path()))
    cap = cv2.VideoCapture(path)
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / 5))
    count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    results, i = [], 0
    s = 0 if side == "ซ้าย" else 1
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as model:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                found = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if found.pose_landmarks:
                    marks = found.pose_landmarks[0]
                    h, w = rgb.shape[:2]
                    p = [(m.x * w, m.y * h) for m in marks]
                    if all(marks[k + s].visibility > 0.5 for k in (11, 13, 15, 23)):
                        r = assess(p, side, options)
                        for a, b in ((7, 11), (11, 13), (13, 15), (15, 19), (11, 23)):
                            pa, pb = [tuple(map(int, p[k + s])) for k in (a, b)]
                            cv2.line(rgb, pa, pb, (0, 220, 180), max(2, w // 250))
                        scale = min(1, 720 / max(h, w))
                        r["image"] = cv2.resize(rgb, None, fx=scale, fy=scale)
                        r["time"] = i / (step * 5)
                        results.append(r)
                bar.progress(min(1.0, i / count), "กำลังวิเคราะห์ท่าทาง")
            i += 1
    cap.release()
    bar.empty()
    return results

st.set_page_config(page_title="ประเมินท่าทางการทำงาน RULA", page_icon="🧍", layout="centered")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Thai:wght@400;600;700&display=swap');
html, body, [class*="st-"]:not([data-testid="stIconMaterial"]) {font-family:'IBM Plex Sans Thai',sans-serif}
.stApp {background:radial-gradient(circle at 50% 0%,#10233f,#070b16 55%); color:#eef4ff}
.stApp p, .stApp label, .stApp h3, .stApp li {color:#eef4ff}
header[data-testid="stHeader"] {background:transparent}
.top {display:flex; justify-content:space-between; align-items:center; margin-bottom:18px; font-weight:700; font-size:1.2rem}
.top i {color:#22e6e6; font-style:normal}
.pill {border:1px solid #22e6e655; border-radius:999px; padding:5px 14px; font-size:.8rem; background:#22e6e612}
.hero {border:1px solid #ffffff1a; border-radius:24px; padding:24px; background:#111a2ecc; box-shadow:0 0 40px #22e6e614}
.hero h1 {font-size:2rem; color:#fff; padding:12px 0 6px}
.hero h1 span {background:linear-gradient(90deg,#22e6e6,#8b5cf6); -webkit-background-clip:text; color:transparent}
.step {font-weight:700; margin:22px 0 6px}
.step b {display:inline-block; width:26px; text-align:center; border-radius:8px; background:#22e6e626; color:#22e6e6; margin-right:8px}
[data-testid="stFileUploaderDropzone"] {background:#0d1526; border:2px dashed #3b4a6b; border-radius:20px; padding:28px}
[data-testid="stRadio"] [role="radiogroup"] {display:grid; grid-template-columns:1fr 1fr; gap:12px}
[data-testid="stRadio"] [role="radiogroup"] label {margin:0; padding:18px; border-radius:18px; border:1px solid #ffffff1f; background:#111a2e}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {border-color:#22e6e6; box-shadow:0 0 18px #22e6e655}
[data-testid="stExpander"] details {background:#111a2e; border-radius:18px; border-color:#ffffff1f}
.stButton button {background:linear-gradient(90deg,#22e6e6,#8b5cf6); border:0; border-radius:16px; padding:15px; box-shadow:0 0 24px #22e6e655}
.stButton button p {color:#06101f !important; font-weight:700; font-size:1.1rem}
.stButton button:disabled {opacity:.6}
.scan {border:1px solid #ffffff1a; border-radius:24px; padding:20px; background:#0d1526; text-align:center; margin-top:18px}
.scan img {width:min(260px,80%); margin:14px 0}
.gauge {width:190px; height:190px; border-radius:50%; margin:20px auto; display:grid; place-items:center}
.gauge span {width:150px; height:150px; border-radius:50%; background:#0d1526; display:grid; place-items:center; font-size:4.5rem; font-weight:700}
.badge {display:table; margin:0 auto 20px; padding:10px 24px; border-radius:999px; font-size:1.2rem; font-weight:700; color:#fff}
.tip {padding:16px 20px; margin:10px 0; border-radius:18px; border:1px solid #22e6e644; background:#111a2e}
</style>""", unsafe_allow_html=True)

st.markdown(
    '<div class="top"><div>RULA<i>.Vision</i></div><div class="pill">🟢 AI พร้อมใช้งาน</div></div>'
    '<div class="hero"><span class="pill">AI 2D Pose Screening</span>'
    '<h1>ท่าทำงานของคุณ<span>เสี่ยงแค่ไหน</span></h1>'
    'อัปโหลดคลิปที่ถ่ายด้านข้าง เห็นลำตัวและแขนชัดเจน มีคนเดียวในภาพ และกล้องนิ่ง</div>'
    '<div class="step"><b>1</b>เลือกคลิปวิดีโอ</div>', unsafe_allow_html=True)

video = st.file_uploader("เลือกคลิปวิดีโอ", type=["mp4", "mov", "avi"], label_visibility="collapsed")
st.markdown('<div class="step"><b>2</b>ด้านที่หันเข้าหากล้อง</div>', unsafe_allow_html=True)
side = st.radio("ด้านที่หันเข้าหากล้อง", ["ซ้าย", "ขวา"], horizontal=True, label_visibility="collapsed")
st.markdown('<div class="step"><b>3</b>ประเภทงานที่ประเมิน</div>', unsafe_allow_html=True)
group = st.selectbox("กลุ่มงาน", list(JOBS))
job = st.selectbox("งานที่ประเมิน", list(JOBS[group]))
with st.expander("ข้อมูลที่กล้องมองไม่ชัด (กรอกตามงานจริง)"):
    force = st.selectbox("น้ำหนักหรือแรงที่ใช้", [0, 1, 2, 3], format_func=lambda i: [
        "น้อยกว่า 2 กก. เป็นครั้งคราว", "2–10 กก. เป็นครั้งคราว",
        "2–10 กก. ค้างหรือทำซ้ำ หรือเกิน 10 กก. เป็นครั้งคราว",
        "เกิน 10 กก. ค้างหรือทำซ้ำ หรือมีแรงกระแทก"][i])
    chk = st.checkbox
    o = {
        "force": force,
        "muscle": int(chk("ค้างท่าเกิน 1 นาที หรือทำซ้ำตั้งแต่ 4 ครั้งต่อนาที")),
        "ua": chk("ยกไหล่") + chk("กางแขน") - chk("มีที่รองแขนหรือพิงรับน้ำหนัก"),
        "la": int(chk("แขนทำงานข้ามกลางลำตัวหรือกางออกด้านข้าง")),
        "wd": int(chk("ข้อมือเบี่ยงซ้ายหรือขวา")),
        "twist": 2 if chk("บิดข้อมือจนเกือบสุด") else 1,
        "nk": chk("คอบิด") + chk("คอเอียง"),
        "tk": chk("ลำตัวบิด") + chk("ลำตัวเอียง"),
        "legs": 2 if chk("ขาและเท้าไม่มีที่รองรับหรือไม่สมดุล") else 1,
    }

run = st.button("⚡ เริ่มวิเคราะห์ท่าทาง", disabled=not video, use_container_width=True)
if not run:
    svg = base64.b64encode("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 250">
<g fill="none" stroke="#22e6e6" stroke-width="2"><path d="M10 30V10H30M170 10H190V30M10 220V240H30M170 240H190V220"/>
<circle cx="100" cy="50" r="12"/><path d="M100 62V85L125 110L150 103" stroke-width="4"/></g>
<path d="M100 85V145L85 210M100 145L115 208" fill="none" stroke="#6d5cf6" stroke-width="4"/>
<g fill="#22e6e6"><circle cx="100" cy="85" r="5"/><circle cx="125" cy="110" r="5"/><circle cx="150" cy="103" r="5"/><circle cx="100" cy="145" r="5"/><circle cx="85" cy="210" r="5"/><circle cx="115" cy="208" r="5"/></g>
<rect x="12" width="176" height="3" fill="#22e6e6" opacity=".7"><animate attributeName="y" values="20;225;20" dur="3.5s" repeatCount="indefinite"/></rect></svg>""".encode()).decode()
    st.markdown(f'<div class="scan">AI POSE SCANNER • STANDBY<br><img src="data:image/svg+xml;base64,{svg}" alt="ภาพจำลองโครงร่าง">'
                '<br><b>พร้อมตรวจจับจุดข้อต่อและคำนวณมุม</b><br>อัปโหลดคลิปแล้วกดเริ่มวิเคราะห์</div>', unsafe_allow_html=True)
else:
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(video.name)[1]) as f:
        f.write(video.getvalue())
    try:
        results = analyze(f.name, side, o, st.progress(0.0))
    finally:
        os.remove(f.name)

    if not results:
        st.error("ตรวจไม่พบร่างกายชัดเจน ลองถ่ายด้านข้างให้เห็นไหล่ ศอก ข้อมือ และสะโพก และเลือกด้านให้ถูก")
        st.stop()

    ranked = sorted(results, key=lambda r: r["total"])
    rep = ranked[int(0.9 * (len(ranked) - 1))]  # เปอร์เซ็นไทล์ 90 ลดผลจากเฟรมที่จับผิด
    text, color = level(rep["total"])
    pct = rep["total"] / 7 * 100
    st.markdown(f'<div class="gauge" style="background:conic-gradient({color} {pct}%, #e5e7eb 0)">'
                f'<span style="color:{color}">{rep["total"]}</span></div>'
                f'<div class="badge" style="background:{color}">{text}</div>', unsafe_allow_html=True)
    if rep["total"] <= 2:
        st.balloons()
    st.image(rep["image"], caption=f"ท่าที่ใช้สรุปผล วินาทีที่ {rep['time']:.1f}")
    st.subheader("คะแนนตามเวลา")
    data = pd.DataFrame({"วินาที": [r["time"] for r in results], "คะแนน RULA": [r["total"] for r in results]})
    st.altair_chart(alt.Chart(data).mark_line(point=True, color="#22e6e6").encode(
        x="วินาที:Q", y=alt.Y("คะแนน RULA:Q", scale=alt.Scale(domain=[1, 7]))), use_container_width=True)

    st.subheader(f"คำแนะนำสำหรับ{job}" if job != "งานอื่น ๆ" else "คำแนะนำ")
    if rep["total"] <= 2:
        st.success("ท่าทางอยู่ในเกณฑ์ยอมรับได้ ควรเปลี่ยนอิริยาบถเป็นระยะและประเมินซ้ำเมื่องานเปลี่ยน")
    else:
        risky = sorted((k for k, (limit, _) in ADVICE.items() if rep[k] >= limit), key=lambda k: -rep[k])
        tips = [f"**{k}** (คะแนน {rep[k]}): {JOBS[group][job].get(k, ADVICE[k][1])}" for k in risky]
        if o["force"] >= 2:
            tips.append("**ภาระงาน**: ใช้อุปกรณ์ช่วยยก หรือแบ่งน้ำหนักให้น้อยลง")
        if o["muscle"]:
            tips.append("**การทำซ้ำหรือค้างท่า**: พักสั้น ๆ เป็นระยะ และสลับงาน")
        for t in tips or ["ทบทวนการจัดสถานีงานโดยรวม และให้ผู้เชี่ยวชาญตรวจสอบ"]:
            st.markdown(f'<div class="tip">\n\n💡 {t}\n\n</div>', unsafe_allow_html=True)

st.caption("ผลนี้เป็นการคัดกรองเบื้องต้นจากภาพ 2 มิติ ควรให้ผู้ประเมินตรวจสอบก่อนนำไปใช้")
