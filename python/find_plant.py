import io, math
from PIL import Image
from ultralytics import YOLO
from botopia import BotopiaAPI
from house_yolo import arm_to

model = YOLO("models/house_yolo11n.pt")
api = BotopiaAPI("http://localhost:8780")
eid = api.create("tb3manipulator")["id"]
api.reset(eid, world="house")
api.step(eid, {"place": {"random": True, "area": [-5.8, -3.8, -0.2, 3.8]}}, dt=1.0)

for pan in [x / 10 for x in range(-15, 16, 3)]:             # right to left, in radians
    r = api.step(eid, arm_to([pan, -0.2, 0, 0.1], 0.4), dt=0.5, image={"view": "gripper", "width": 640})
    res = model.predict(Image.open(io.BytesIO(r["image"])), conf=0.5, verbose=False)[0]
    plants = [b for b in res.boxes if model.names[int(b.cls)] == "plant"]
    if plants:
        x0, _, x1, _ = plants[0].xyxy[0].tolist()
        off = ((x0 + x1) / 2 - 320) / 320 * math.radians(31)    # 62° field of view: half is 31°
        print(f"a plant at {math.degrees(pan - off):.0f}° (score {float(plants[0].conf):.2f})")
        break
else:
    print("no plant here")
api.close(eid)
