"""MQTT publisher: sends processed results to Mosquitto, where Telegraf picks them
up and writes them to InfluxDB.

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import json

import paho.mqtt.client as mqtt

from . import config as C


class Publisher:
    def __init__(self):
        try:   # paho-mqtt 2.x
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="hum-server")
        except AttributeError:   # paho-mqtt 1.x
            self.client = mqtt.Client(client_id="hum-server")
        self.client.connect_async(C.MQTT_HOST, C.MQTT_PORT, keepalive=30)
        self.client.loop_start()   # background thread; reconnects automatically

    def publish(self, topic, payload):
        info = self.client.publish(topic, json.dumps(payload), qos=1)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            print(f"[mqtt] publish to {topic} failed (rc={info.rc}); is Mosquitto running?")

    def close(self):
        self.client.loop_stop()
        self.client.disconnect()
