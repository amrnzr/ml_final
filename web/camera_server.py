from asyncio import wait_for
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
from secrets import token_urlsafe
import time
from urllib.parse import urlsplit
from weakref import WeakValueDictionary

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "1048576")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np
from starlette.concurrency import run_in_threadpool
from starlette.routing import Mount, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect
import streamlit as st

from web.pushups import ALLOWED_POINTS, PushupProcessor, create_detector, pose_buffer
from web.side_model import side_model

sessions = WeakValueDictionary()
logger = logging.getLogger(__name__)


def new_session():
    key, processor = token_urlsafe(24), PushupProcessor()
    sessions[key] = processor
    return key, processor


def process_jpeg(processor, detector, payload, timestamp):
    try:
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    if image is None or max(image.shape[:2]) > 640:
        return None
    return processor.process(image, detector, timestamp)


def parse_landmarks(payload):
    if len(payload) > 4096:
        raise ValueError("Pose message is too large")
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError("Expected a pose message")
    width, height, rows = data.get("width"), data.get("height"), data.get("points")
    if (type(width) is not int or type(height) is not int or not 1 <= min(width, height) <= max(width, height) <= 640
            or not isinstance(rows, list) or len(rows) > len(ALLOWED_POINTS)):
        raise ValueError("Invalid pose dimensions or landmark count")
    points = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("Invalid landmark")
        index, x, y, visibility = row
        if (type(index) is not int or index not in ALLOWED_POINTS or index in points
                or any(type(value) not in (int, float) or not -4 <= value <= 5
                       for value in (x, y, visibility)) or not 0 <= visibility <= 1):
            raise ValueError("Invalid landmark values")
        points[index] = (x, y, visibility)
    return width, height, points


async def camera_socket(socket):
    origin = urlsplit(socket.headers.get("origin", ""))
    if origin.scheme not in ("http", "https") or origin.netloc != socket.headers.get("host"):
        await socket.close(code=1008)
        return
    processor = sessions.get(socket.path_params["key"])
    if processor is None or not processor.attach():
        await socket.close(code=1008)
        return
    detector = None
    try:
        await socket.accept()
        last = -1
        while True:
            message = await wait_for(socket.receive(), timeout=15)
            if message["type"] == "websocket.disconnect":
                break
            action = message.get("text")
            if action == "start":
                processor.start()
            elif action == "stop":
                processor.stop()
            elif action is not None:
                try:
                    width, height, points = parse_landmarks(action)
                except (ValueError, RecursionError):
                    await socket.close(code=1003)
                    break
                analysis = await run_in_threadpool(processor.process_landmarks, width, height, points)
                await socket.send_json({"type": "analysis", "count": analysis["count"], "caption": analysis["caption"]})
            elif action is None:
                payload = message.get("bytes") or b""
                now = time.monotonic_ns() // 1_000_000
                if not 0 < len(payload) <= 180_000 or not payload.startswith(b"\xff\xd8"):
                    await socket.close(code=1003)
                    break
                if last >= 0 and now - last < 50:
                    await socket.send_json({"type": "skip"})
                    continue
                last = now
                if detector is None:
                    detector = await run_in_threadpool(create_detector)
                analysis = await run_in_threadpool(process_jpeg, processor, detector, payload, now)
                if analysis is None:
                    await socket.close(code=1003)
                    break
                await socket.send_json({"type": "analysis", **analysis})
    except WebSocketDisconnect:
        pass
    except TimeoutError:
        await socket.close(code=1000)
    except Exception:
        logger.exception("Camera processing failed")
        try:
            await socket.close(code=1011)
        except RuntimeError:
            pass
    finally:
        processor.detach()
        if detector is not None:
            await run_in_threadpool(detector.close)


@asynccontextmanager
async def load_assets(_app):
    side_model()
    pose_buffer()
    yield


app = st.App(
    Path(__file__).with_name("app.py"),
    lifespan=load_assets,
    routes=[
        WebSocketRoute("/coach-camera/{key}", camera_socket),
        Mount("/coach-pose", app=StaticFiles(directory=Path(__file__).with_name("pose_assets")), name="coach-pose"),
    ],
)
