from djitellopy import Tello
from pathlib import Path
import json
import time
from datetime import datetime
import cv2
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.jobstores.memory import MemoryJobStore
from tzlocal import get_localzone

jobstores = {
    'default': MemoryJobStore()
}
scheduler = AsyncIOScheduler(jobstores = jobstores, timezone = get_localzone())

@scheduler.scheduled_job('interval', weeks = 2, start_date = '2024-08-01')
def fly_drone():
    FILE = Path('resources/path.json')
    path_data = json.load(FILE.open())

    tello = Tello()
    tello.connect()

    tello.enable_mission_pads()
    tello.set_mission_pad_detection_direction(1)  # forward detection only

    i = 0
    dir = f'datasets/drone_images/{datetime.now().strftime("%Y%m%d%h")}'
    Path(dir).mkdir(parents=True, exist_ok=True)

    tello.takeoff()

    for i in path_data['path']:
        tello.send_rc_control(i['x'], i['y'], i['z'], i['r'])
        time.sleep(2)
        frame_read = tello.get_frame_read()
        d = datetime.now().strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(f"{dir}/p{i}_{d}.png", frame_read.frame)
        i += 1

    for i in reversed(path_data['path']):
        tello.send_rc_control(-i['x'], -i['y'], -i['z'], -i['r'])

    while pad != 1:
        if pad == 3:
            tello.move_back(30)
            tello.rotate_clockwise(90)

        if pad == 4:
            tello.move_up(30)
            tello.flip_forward()

        pad = tello.get_mission_pad_id()

    tello.disable_mission_pads()
    tello.land()
    tello.end()