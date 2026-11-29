// uplink.c -- TCP clip streaming + MQTT level/status.
//
// Clip protocol (one TCP connection per clip):
//   "HUM1 <device_id> <sample_rate>\n" then raw int16 little-endian mono PCM until close.
//
// MQTT topics:
//   hum/level               {"device","rms_db","noise_db","streaming","rssi"} every 2 s
//   hum/status/<device_id>  "online" (retained) on connect; Last Will "offline" (retained)
//
// AI disclosure: drafted with assistance from Claude (Anthropic); reviewed by the team.
#include <stdio.h>
#include <string.h>
#include "uplink.h"
#include "app_config.h"
#include "credentials.h"
#include "wifi_station.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "mqtt_client.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include <fcntl.h>

#define CONNECT_TIMEOUT_S 2

static const char *TAG = "uplink";

typedef enum { MSG_START, MSG_DATA, MSG_END } msg_type_t;
typedef struct {
    uint8_t type;
    int16_t pcm[FRAME];
} uplink_msg_t;

static QueueHandle_t s_queue;
static volatile bool s_clip_failed = false;
static uplink_msg_t s_tx;                     // only touched by the audio task

static esp_mqtt_client_handle_t s_mqtt;
static volatile bool s_mqtt_up = false;
static char s_status_topic[64];

// ---------------- TCP side (runs in its own task) ----------------
static int connect_server(void)
{
    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(AUDIO_PORT);
    if (inet_pton(AF_INET, SERVER_IP, &addr.sin_addr) != 1) {
        ESP_LOGE(TAG, "bad SERVER_IP \"%s\"", SERVER_IP);
        return -1;
    }
    int sock = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
    if (sock < 0) return -1;
    struct timeval tv = {.tv_sec = 2, .tv_usec = 0};
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    // Non-blocking connect with a 2 s limit. A blocking connect() to an unreachable
    // host can hang ~18 s, filling the queue and dropping audio frames.
    int flags = fcntl(sock, F_GETFL, 0);
    fcntl(sock, F_SETFL, flags | O_NONBLOCK);
    int rc = connect(sock, (struct sockaddr *)&addr, sizeof(addr));
    if (rc != 0 && errno == EINPROGRESS) {
        fd_set wfds;
        FD_ZERO(&wfds);
        FD_SET(sock, &wfds);
        struct timeval ctv = {.tv_sec = CONNECT_TIMEOUT_S, .tv_usec = 0};
        rc = -1;
        if (select(sock + 1, NULL, &wfds, NULL, &ctv) > 0) {
            int err = 0;
            socklen_t len = sizeof(err);
            getsockopt(sock, SOL_SOCKET, SO_ERROR, &err, &len);
            if (err == 0) rc = 0; else errno = err;
        } else {
            errno = ETIMEDOUT;
        }
    }
    if (rc != 0) {
        ESP_LOGW(TAG, "can't reach audio server %s:%d (errno %d) -- check SERVER_IP and the firewall",
                 SERVER_IP, AUDIO_PORT, errno);
        close(sock);
        return -1;
    }
    fcntl(sock, F_SETFL, flags);   // back to blocking for send()
    return sock;
}

static bool send_all(int sock, const void *data, size_t len)
{
    const uint8_t *p = data;
    while (len > 0) {
        int n = send(sock, p, len, 0);
        if (n <= 0) return false;
        p += n;
        len -= n;
    }
    return true;
}

static void tcp_task(void *arg)
{
    static uplink_msg_t msg;                  // static: 1 KB, keeps the task stack small
    int sock = -1;
    for (;;) {
        xQueueReceive(s_queue, &msg, portMAX_DELAY);
        switch (msg.type) {
        case MSG_START: {
            if (sock >= 0) close(sock);
            sock = connect_server();
            if (sock >= 0) {
                char header[64];
                int n = snprintf(header, sizeof(header), "HUM1 %s %d\n", DEVICE_ID, SAMPLE_RATE);
                if (!send_all(sock, header, n)) { close(sock); sock = -1; }
            }
            s_clip_failed = (sock < 0);
            break;
        }
        case MSG_DATA:
            if (sock >= 0 && !send_all(sock, msg.pcm, sizeof(msg.pcm))) {
                ESP_LOGW(TAG, "server closed the connection");
                close(sock);
                sock = -1;
                s_clip_failed = true;
            }
            break;
        case MSG_END:
            if (sock >= 0) {
                shutdown(sock, SHUT_WR);      // tells the server the clip is complete
                close(sock);
                sock = -1;
            }
            break;
        }
    }
}

// ---------------- Audio-task API ----------------
bool uplink_clip_begin(void)
{
    s_clip_failed = false;
    s_tx.type = MSG_START;
    return xQueueSend(s_queue, &s_tx, 0) == pdTRUE;
}

bool uplink_clip_frame(const int16_t *pcm)
{
    s_tx.type = MSG_DATA;
    memcpy(s_tx.pcm, pcm, sizeof(s_tx.pcm));
    return xQueueSend(s_queue, &s_tx, 0) == pdTRUE;
}

void uplink_clip_end(void)
{
    s_tx.type = MSG_END;
    // END must arrive, or the server waits for its timeout; allow a short wait.
    xQueueSend(s_queue, &s_tx, pdMS_TO_TICKS(100));
}

bool uplink_clip_failed(void) { return s_clip_failed; }

// ---------------- MQTT ----------------
static void mqtt_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (id == MQTT_EVENT_CONNECTED) {
        s_mqtt_up = true;
        ESP_LOGI(TAG, "MQTT connected to %s", MQTT_BROKER_URI);
        esp_mqtt_client_publish(s_mqtt, s_status_topic, "online", 0, 1, 1);
    } else if (id == MQTT_EVENT_DISCONNECTED) {
        s_mqtt_up = false;
        ESP_LOGW(TAG, "MQTT disconnected (esp-mqtt will retry)");
    } else if (id == MQTT_EVENT_ERROR) {
        ESP_LOGW(TAG, "MQTT error; check MQTT_BROKER_URI and that Mosquitto listens on the LAN");
    }
}

void uplink_publish_level(float rms_db, float noise_db, bool recording)
{
    if (!s_mqtt_up) return;
    int rssi = 0;
    wifi_get_rssi(&rssi);
    char msg[160];
    int n = snprintf(msg, sizeof(msg),
                     "{\"device\":\"%s\",\"rms_db\":%.1f,\"noise_db\":%.1f,\"streaming\":%d,\"rssi\":%d}",
                     DEVICE_ID, rms_db, noise_db, recording ? 1 : 0, rssi);
    // enqueue = handed to the MQTT task; the audio task never waits on the network
    esp_mqtt_client_enqueue(s_mqtt, "hum/level", msg, n, 0, 0, true);
}

void uplink_start(void)
{
    s_queue = xQueueCreate(UPLINK_QUEUE_LEN, sizeof(uplink_msg_t));
    configASSERT(s_queue);
    xTaskCreatePinnedToCore(tcp_task, "tcp_uplink", 4096, NULL, 5, NULL, 0);

    uint8_t mac[6];
    esp_read_mac(mac, ESP_MAC_WIFI_STA);
    static char client_id[48];
    snprintf(client_id, sizeof(client_id), "%s-%02x%02x%02x", DEVICE_ID, mac[3], mac[4], mac[5]);
    snprintf(s_status_topic, sizeof(s_status_topic), "hum/status/%s", DEVICE_ID);

    esp_mqtt_client_config_t cfg = {
        .broker.address.uri = MQTT_BROKER_URI,
        .credentials.client_id = client_id,
        .session.keepalive = 30,
        .session.last_will = {
            .topic = s_status_topic,
            .msg = "offline",
            .qos = 1,
            .retain = 1,
        },
    };
    s_mqtt = esp_mqtt_client_init(&cfg);
    esp_mqtt_client_register_event(s_mqtt, ESP_EVENT_ANY_ID, mqtt_event, NULL);
    esp_mqtt_client_start(s_mqtt);
}
