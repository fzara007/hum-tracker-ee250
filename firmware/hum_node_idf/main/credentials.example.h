// credentials.example.h -- copy to credentials.h (same folder) and fill in.
// credentials.h is in .gitignore; remove your WiFi password before zipping/submitting.
//
// AI disclosure: drafted with assistance from Claude (Anthropic); reviewed by the team.
#pragma once

// Campus WiFi with a login page / WPA2-Enterprise won't work. Use a phone hotspot.
#define WIFI_SSID        "your-wifi-name"
#define WIFI_PASSWORD    "your-wifi-password"

// The laptop running server/main.py and Mosquitto. Must be on the same network as
// the ESP32 (if the server runs in a VM, use bridged networking and `hostname -I`).
#define SERVER_IP        "172.20.10.4"
#define AUDIO_PORT       5005
#define MQTT_BROKER_URI  "mqtt://172.20.10.4:1883"

// Name for this node; becomes the "device" tag in InfluxDB/Grafana.
#define DEVICE_ID        "esp32-room"
