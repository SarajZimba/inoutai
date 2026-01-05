from flask import Flask
from flask_cors import CORS
from flask_socketio import SocketIO
import atexit

# Create app
app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")
from mydb import load_camera_config

# Register IN/OUT module
from in_out import register_inout_sockets
register_inout_sockets(socketio)

# (Optional) also register pose detection
from socketposition import register_pose_sockets
register_pose_sockets(socketio)

# from textreader import register_text_sockets
# # Register text reader sockets
# register_text_sockets(socketio)

from textreader import register_image_text_sockets
register_image_text_sockets(socketio)


# @socketio.on("connect")
# def on_connect():
#     socketio.emit("message", {"type": "info", "text": "Connected to detection server"})



@socketio.on("connect")
def on_connect(auth):
    try:
        outlet_name = auth.get("outlet_name")
        camera_id = auth.get("camera_id")

        if not outlet_name or not camera_id:
            socketio.emit("message", {
                "type": "error",
                "text": "Missing outlet_name or camera_id"
            })
            return

        camera_cfg = load_camera_config(outlet_name, camera_id)

        socketio.emit("message", {
            "type": "info",
            "text": "Connected to detection server"
        })

        socketio.emit("camera_config", {
            "outlet_name": outlet_name,
            "camera_id": camera_id,
            "config": camera_cfg
        })

    except Exception as e:
        socketio.emit("message", {
            "type": "error",
            "text": str(e)
        })



def cleanup():
    print("Cleaning up resources...")

atexit.register(cleanup)


if __name__ == "__main__":
    print("Starting detection server on http://0.0.0.0:8017")
    socketio.run(app, host="0.0.0.0", port=8017, allow_unsafe_werkzeug=True)