// wifi_station.h -- connect to WiFi as a station and keep reconnecting.
// AI disclosure: drafted with assistance from Claude (Anthropic); reviewed by the team.
#pragma once
#include <stdbool.h>
#include "esp_err.h"

void wifi_connect_start(void);              // starts WiFi; returns immediately
void wifi_wait_connected(void);             // blocks until we have an IP
bool wifi_is_connected(void);
esp_err_t wifi_get_rssi(int *out_rssi);     // error if not associated
