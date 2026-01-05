import mysql.connector

def get_db():
    return mysql.connector.connect(
        host="localhost",
        user="user",
        password="",
        database="inandoutcounter"
    )

def load_camera_config(outlet_name, camera_id):
    conn = get_db()
    cur = conn.cursor(dictionary=True)

    cur.execute("""
        SELECT line_mode, in_direction, line_x_ratio, line_y_ratio, rotate_frame
        FROM camera_direction_config
        WHERE outlet_name=%s AND camera_id=%s
        ORDER BY updated_at DESC
        LIMIT 1
    """, (outlet_name, camera_id))

    row = cur.fetchone()
    cur.close()
    conn.close()

    if not row:
        raise RuntimeError("Camera configuration not found")

    return row


def update_camera_config_db(outlet_name, camera_id, cfg):
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        UPDATE camera_direction_config
        SET line_mode = %s,
            in_direction = %s,
            line_x_ratio = %s,
            line_y_ratio = %s,
            rotate_frame = %s,
            updated_at = NOW()
        WHERE outlet_name = %s AND camera_id = %s
    """, (
        cfg["line_mode"],
        cfg["in_direction"],
        cfg["line_x_ratio"],
        cfg["line_y_ratio"],
        cfg["rotate_frame"],
        outlet_name,
        camera_id
    ))

    if cur.rowcount == 0:
        raise RuntimeError(f"No config found for outlet '{outlet_name}' and camera '{camera_id}'")

    conn.commit()
    cur.close()
    conn.close()