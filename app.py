import os, math, tempfile, urllib.request
import cv2
import mediapipe as mp
import streamlit as st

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
.hero {padding:40px 32px; border-radius:28px; color:#fff; text-align:center;
 background:linear-gradient(120deg,#4f46e5,#db2777,#ea580c,#4f46e5); background-size:300% 300%; animation:flow 10s ease infinite}
.hero h1 {color:#fff; font-size:2.3rem; margin:0; padding:0}
.hero p {margin:10px 0 0}
@keyframes flow {0%,100% {background-position:0% 50%} 50% {background-position:100% 50%}}
.steps {display:flex; gap:12px; flex-wrap:wrap; margin:18px 0}
.steps div {flex:1; min-width:150px; padding:14px; border-radius:18px; color:#fff; font-weight:600; text-align:center}
[data-testid="stFileUploaderDropzone"] {border:2px dashed #db2777; border-radius:20px}
.stButton button {background:linear-gradient(90deg,#4f46e5,#db2777); color:#fff; border:0; border-radius:999px; padding:14px; transition:transform .2s, box-shadow .2s}
.stButton button:hover {color:#fff; transform:translateY(-3px); box-shadow:0 10px 24px #db277766}
.gauge {width:190px; height:190px; border-radius:50%; margin:20px auto; display:grid; place-items:center; animation:pop .6s ease-out}
.gauge span {width:150px; height:150px; border-radius:50%; background:#fff; display:grid; place-items:center; font-size:4.5rem; font-weight:700}
.badge {display:table; margin:0 auto 20px; padding:10px 24px; border-radius:999px; color:#fff; font-size:1.2rem; font-weight:700}
.tip {padding:16px 20px; margin:10px 0; border-radius:18px; color:#1e1b4b; background:linear-gradient(100deg,#e0e7ff,#fce7f3)}
@keyframes pop {from {transform:scale(.6); opacity:0}}
@media (prefers-reduced-motion:reduce) {.hero,.gauge {animation:none}}
</style>""", unsafe_allow_html=True)

st.markdown(
    '<div class="hero"><h1>ท่าทำงานของคุณเสี่ยงแค่ไหน</h1><p>ประเมินท่าทางด้วย RULA จากคลิปวิดีโอ</p></div>'
    '<div class="steps"><div style="background:#4f46e5">🎥 1. ถ่ายด้านข้าง<br>กล้องนิ่ง คนเดียว</div>'
    '<div style="background:#db2777">⬆️ 2. อัปโหลดคลิป<br>เลือกด้านที่เห็น</div>'
    '<div style="background:#c2410c">✨ 3. รับผลประเมิน<br>พร้อมคำแนะนำ</div></div>', unsafe_allow_html=True)

video = st.file_uploader("เลือกคลิปวิดีโอ", type=["mp4", "mov", "avi"])
side = st.radio("ด้านที่หันเข้าหากล้อง", ["ซ้าย", "ขวา"], horizontal=True)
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

if video and st.button("ประเมินความเสี่ยง", type="primary", use_container_width=True):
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
    st.line_chart({"วินาที": [r["time"] for r in results],
                   "คะแนน RULA": [r["total"] for r in results]}, x="วินาที", y="คะแนน RULA")

    st.subheader("คำแนะนำ")
    if rep["total"] <= 2:
        st.success("ท่าทางอยู่ในเกณฑ์ยอมรับได้ ควรเปลี่ยนอิริยาบถเป็นระยะและประเมินซ้ำเมื่องานเปลี่ยน")
    else:
        tips = [f"**{k}** (คะแนน {rep[k]}): {t}" for k, (limit, t) in ADVICE.items() if rep[k] >= limit]
        if o["force"] >= 2:
            tips.append("**ภาระงาน**: ใช้อุปกรณ์ช่วยยก หรือแบ่งน้ำหนักให้น้อยลง")
        if o["muscle"]:
            tips.append("**การทำซ้ำหรือค้างท่า**: พักสั้น ๆ เป็นระยะ และสลับงาน")
        for t in tips or ["ทบทวนการจัดสถานีงานโดยรวม และให้ผู้เชี่ยวชาญตรวจสอบ"]:
            st.markdown(f'<div class="tip">\n\n💡 {t}\n\n</div>', unsafe_allow_html=True)

st.caption("ผลนี้เป็นการคัดกรองเบื้องต้นจากภาพ 2 มิติ ควรให้ผู้ประเมินตรวจสอบก่อนนำไปใช้")
