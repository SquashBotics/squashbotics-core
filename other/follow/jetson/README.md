# follow on the Jetson

- Code: `~/follow/follow/` (this repo's `follow/` package, copied over); OpenCV: `~/follow/lib`
  (`pip install --target`), because the system OpenCV is broken by a newer NumPy.
- Service: `follow-robot.service` (this folder): joins the ESP32's "SRB-1" Wi-Fi, runs
  `python3 -m follow.robot`, returns to CA-Guest when stopped. Starts DISARMED.
  `sudo systemctl start|stop follow-robot`
- Control page: `http://<jetson on SRB-1, e.g. 192.168.4.3>:8090` from a phone/laptop on SRB-1
  (or `http://192.168.55.1:8090` over the USB cable). Set target, Arm, STOP (space bar = STOP).
- Camera: the recorder's stream, camera 1 (`zed-stream`, preview raised to 30 fps by
  `/etc/systemd/system/zed-stream.service.d/preview-30fps.conf`).
- Don't open the ESP32's own joystick page at the same time: both would send commands.
