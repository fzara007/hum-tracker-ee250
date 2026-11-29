HUM TRACKER -- EE 250 Final Project
====================================

Team members: <Name 1>, <Name 2>

An ESP32 with an INMP441 microphone listens for humming or singing. When it hears
something voice-like, it streams the clip to a Python server. The server tracks pitch,
decides whether the clip is humming, singing, talking or noise, tries to identify the
song, and publishes the result over MQTT. Telegraf writes the results to InfluxDB and
Grafana shows how often, how long, and what songs we sing.

DATA FLOW
---------
  ESP32 + INMP441  --TCP socket (raw PCM clips)-->  server/main.py (laptop)
  ESP32            --MQTT hum/level (mic level)-->  Mosquitto
  server/main.py   --HTTPS-->  ACRCloud humming API (optional)
  server/main.py   --MQTT hum/events, hum/sessions-->  Mosquitto
  Mosquitto  -->  Telegraf  --HTTPS-->  InfluxDB (humdb)  -->  Grafana dashboard

Processing happens in two places:
  * ESP32 (edge): 512-point FFT per 32 ms frame. A frame counts as voice-like if it is
    10 dB above an adaptive noise floor AND >= 50% of its 100-4000 Hz energy is in
    100-1000 Hz. A leaky counter of voice frames starts a clip; 1.5 s of quiet ends it.
    0.5 s of pre-roll audio is kept so phrases aren't cut off.
  * Server: 70 Hz high-pass filter, pYIN pitch tracking, then features (voiced ratio,
    held-note coverage, 3-8 kHz energy share, consonant-burst rate) and a multi-
    condition rule for noise/speech/humming/singing. Song ID uses ACRCloud first, then a
    local melody matcher (key-shifted subsequence dynamic time warping against melodies
    we enrolled ourselves).

FILES
-----
  firmware/hum_node_idf/             ESP32-S3 firmware (ESP-IDF) -- the main version
    main/main.c                      I2S mic, clip state machine, audio task
    main/voice_detect.c              on-board FFT voice detector + adaptive noise floor
    main/uplink.c                    TCP clip streaming task + MQTT level/status (esp-mqtt)
    main/wifi_station.c              WiFi station with auto-reconnect
    main/status_led.c                onboard RGB LED (led_strip component)
    main/app_config.h                pins and tunable parameters
    main/credentials.example.h       copy to credentials.h; WiFi + server IP
  server/main.py                     server entry point (receiver + worker + sessions)
  server/receiver.py                 TCP socket server for audio clips
  server/processing.py               filtering, pitch tracking, features, classification
  server/song_id.py                  ACRCloud client + local DTW melody matcher
  server/publisher.py                MQTT publisher
  server/config.py                   all settings and thresholds
  tools/send_wav.py                  stream an audio file to the server (simulates the ESP32)
  tools/analyze_clip.py              print features/classification for files (threshold tuning)
  tools/enroll_song.py               add a hummed reference melody to the local library by hand
  tools/eval_library.py              measure song-library accuracy and suggest match thresholds
  tools/make_test_audio.py           generate synthetic test clips
  tools/collect.py                   record labeled training clips for the ML classifier
  tools/train_model.py               train + evaluate the classifier, save data/model.joblib
  tools/acr_probe.py                 send labeled clips to ACRCloud once to pick the tie-breaker threshold
  tools/spotify_login.py             one-time Spotify login for sing-along detection
  server/spotify_link.py             asks Spotify what was playing during a clip
  server/model.py                    ML classifier (random forest on audio features + MFCCs)
  server/training.py                 training, safety check, background retraining
  telegraf/hum.conf                  Telegraf: MQTT -> InfluxDB
  mosquitto/hum.conf                 Mosquitto listener open to the LAN
  grafana/hum_dashboard.json         Grafana dashboard (import it)

SETUP AND RUNNING
-----------------
Assumes the InfluxDB 1.x (HTTPS + login), Telegraf and Grafana setup from the TIG lab.

1. Python server
     sudo apt install python3-venv ffmpeg
     python3 -m venv .venv && source .venv/bin/activate
     pip install -r requirements.txt
     cp .env.example .env          # then edit if needed

2. Mosquitto (MQTT broker)
     sudo apt install mosquitto mosquitto-clients
     sudo cp mosquitto/hum.conf /etc/mosquitto/conf.d/hum.conf
     sudo systemctl restart mosquitto
     mosquitto_sub -t 'hum/#' -v   # leave open in a terminal to watch messages

3. InfluxDB database (once). Use your lab admin login:
     influx -ssl -unsafeSsl -username admin -password '<admin pw>' \
       -execute "CREATE DATABASE humdb"
     influx -ssl -unsafeSsl -username admin -password '<admin pw>' \
       -execute "GRANT ALL ON humdb TO telegraf"
   (Run each command as ONE line if you copy it out of a PDF.)

4. Telegraf (a second instance, separate from the lab's CPU one)
     export INFLUX_URL=https://localhost:8086
     export INFLUX_USER=telegraf
     export INFLUX_PASSWORD='<telegraf pw>'
     telegraf --config telegraf/hum.conf --test   # syntax check
     telegraf --config telegraf/hum.conf

5. Grafana (http://localhost:3000)
     Configuration > Data Sources > Add > InfluxDB
       Name: HumDB   (the dashboard expects exactly this name)
       Query language: InfluxQL, URL: https://localhost:8086, Skip TLS Verify: on
       Database: humdb, User/Password: a user that can read humdb
     Dashboards > Manage > Import > Upload grafana/hum_dashboard.json

6. Start the server
     python -m server.main

7. Test without the microphone
     python tools/make_test_audio.py data/test_audio
     python tools/enroll_song.py data/test_audio/hum_twinkle.wav --title "Twinkle Twinkle Little Star" --artist Traditional
     python tools/send_wav.py data/test_audio/hum_twinkle_key2.wav --realtime
     python tools/send_wav.py data/test_audio/speech.wav --realtime
   Phone recordings work too: python tools/send_wav.py my_hum.m4a --realtime

8. ESP32-S3 firmware (ESP-IDF 6.x, same version as the labs: 6.0.2)
     cd firmware/hum_node_idf
     cp main/credentials.example.h main/credentials.h   # WiFi, SERVER_IP, MQTT_BROKER_URI
     idf.py set-target esp32s3
     idf.py build                   # first build downloads the mqtt + led_strip components
     idf.py -p <PORT> flash monitor
   Pins and thresholds are in main/app_config.h.
   Wiring (INMP441 -> ESP32-S3-DevKitC-1):
     VDD->3.3V, GND->GND, L/R->GND, WS->GPIO4, SCK->GPIO5, SD->GPIO6
   Onboard RGB LED: flashes blue when it hears sound, solid green while recording.
   It is on GPIO 38 (board v1.1) or GPIO 48 (v1.0): set RGB_LED_GPIO in app_config.h.
   Serial monitor shows "voice detected ... -> recording" and "clip ended (quiet): 4.2 s".
   The node also publishes "online"/"offline" (Last Will) on hum/status/<DEVICE_ID>.

9. ACRCloud (cloud song ID + tie-breaker)
     Sign up at acrcloud.com and create an Audio & Video Recognition project that includes
     humming recognition. Put the host (e.g. identify-us-west-2.acrcloud.com), access key
     and secret in .env as ACR_HOST, ACR_ACCESS_KEY, ACR_ACCESS_SECRET, then restart.
     The free trial lasts 14 days. Without keys, the local melody matcher is used.
     - Humming/singing clips: the musical section (max 12 s, ACRCloud's limit) is sent for
       song identification; if there's no match, the local matcher is tried.
     - Tie-breaker: if the ML model says speech/noise but the rules say humming/singing,
       the clip is sent to ACRCloud. A match scoring >= ACR_TIEBREAK_MIN_SCORE makes it
       music (the event's "classifier" tag becomes "api"); no match changes nothing.
     - Pick the threshold from real scores: python tools/acr_probe.py
       (sends up to 10 labeled clips per label once, saves data/acr_probe.csv).

10. Spotify sing-along detection (needs Spotify Premium for developer-mode apps)
     For humming/singing clips, the server asks Spotify what was playing during the
     clip; if something was, the clip gets that song (song_source = spotify). Works for
     any language (e.g. K-pop), since no audio recognition is involved.
     Order of song identification: Spotify -> local melody library -> ACRCloud.
     Tie-breaker: if the ML model says speech/noise but the rules say humming/singing
     and Spotify was playing during the clip, it counts as a sing-along (classifier tag
     "spotify"). Music from a speaker often makes the model hear "speech".
     a. https://developer.spotify.com/dashboard -> Create app.
        Redirect URI: http://127.0.0.1:8888/callback   (Spotify rejects "localhost")
        API: Web API.
     b. Put the Client ID and Client Secret in .env (SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET).
     c. In the VM (venv active): python tools/spotify_login.py
        Log in in the browser that opens. The token is saved to data/.spotify_token
        (private; the server refreshes it). Running it again shows what's playing.
     d. Restart the server; it prints "Spotify sing-along: on".

11. Self-filling song library (local melody matching)
     Every Spotify sing-along teaches the server that song: the clip's pitch contour
     (melody only, no audio, a few KB) is saved to data/library/ under that song,
     up to 8 takes per song (oldest replaced). When Spotify is idle, a hummed/sung
     clip is matched against the library: key-shifted subsequence DTW on the pitch
     contour, nearest song wins if its melody error < DTW_MAX_COST and it beats the
     runner-up by DTW_MIN_MARGIN (otherwise "unknown").
     Song identification order: Spotify -> local library -> ACRCloud -> unknown.
     Check accuracy once a few songs have 2+ takes:
       python tools/eval_library.py
     (leave-one-out test on known songs + "song not in library" test; suggests
     DTW_MAX_COST / DTW_MIN_MARGIN; report in data/library_report.txt)
     Add a song by hand (no Spotify):  python tools/enroll_song.py clip.wav --title ... --artist ...

ML CLASSIFIER (humming / singing / speech / noise)
--------------------------------------------------
The server classifies clips with a small random forest trained on our own recordings,
and falls back to hand-tuned rules if no model has been trained yet.
Features: the rule measurements (pitched share, held notes, 1-3 kHz formant energy,
3-8 kHz energy, consonant bursts, pitch) + MFCC means/std + spectral flatness/centroid.

1. With the server running, label what you're about to record:
     python tools/collect.py humming    (then hum ~15 clips)
     python tools/collect.py singing    (sing ~15 clips)
     python tools/collect.py speech     (talk ~15 clips)
     python tools/collect.py noise      (silence/background ~15 clips)
     python tools/collect.py stop
     python tools/collect.py status     (clips per label)
2. Train and evaluate (5-fold cross-validation, compared against the rules):
     python tools/train_model.py
   This prints accuracy and confusion matrices, saves data/model.joblib and writes the
   report to data/model_report.txt.
3. Restart the server. It prints "Classifier: trained model (...)". Each event records
   kind (model), kind_confidence, and rule_kind (what the rules would have said).
   Set USE_MODEL=false in .env to go back to the rules.
   Division of labor: the model decides music vs. not-music; when the model and the
   rules both say music, the rules decide humming vs. singing (their 1-3 kHz formant
   measure held up better in background noise). HUM_SING_FROM_RULES=false disables.
4. Continuous learning (automatic): every clip that Spotify (sing-along) or ACRCloud
   (song match) confirms as music is saved as an extra training example in
   data/auto_train.jsonl (35 feature numbers, no audio; humming vs. singing label from
   the rules). After every RETRAIN_EVERY (25) new ones, the server retrains in the
   background and swaps in the new model. Safety check: using cross-validation on the
   HAND-LABELED clips only, the confirmed clips are used only if they don't lower
   accuracy there (otherwise the hand-labeled-only model is kept). Confirmed clips
   count half as much as hand-labeled ones (AUTO_SAMPLE_WEIGHT). AUTO_TRAIN=false
   turns it off; python tools/train_model.py --no-auto trains without them.

TUNING (do this with real recordings)
-------------------------------------
Thresholds were first set using synthetic clips (tools/make_test_audio.py). Record
5-10 real clips each of humming, singing, and talking, then run
  python tools/analyze_clip.py clips/*.wav
and adjust MIN_NOTE_COVERAGE, SING_HF_RATIO, SING_BURST_RATE, DTW_MAX_COST in .env.
On the ESP32 (main/app_config.h): lower GAIN_SHIFT if audio is too quiet; raise
LOUDNESS_MARGIN_DB if clips trigger too often.

TROUBLESHOOTING
---------------
* ESP32 can't reach the server or broker:
  - Laptop and ESP32 must be on the same network. Campus WiFi often blocks
    device-to-device traffic or needs a login; use a phone hotspot.
  - Allow ports 5005 and 1883 through the laptop firewall.
  - WSL2: the ESP32 can't reach WSL directly. Either set networkingMode=mirrored in
    %UserProfile%\.wslconfig (Windows 11), or forward ports in an admin PowerShell:
      netsh interface portproxy add v4tov4 listenport=5005 listenaddress=0.0.0.0 connectport=5005 connectaddress=<WSL IP>
    (same for 1883). Use the WINDOWS IP as SERVER_IP in credentials.h.
  - VM (like the MQTT lab): use bridged networking and the IP from `hostname -I`.
* Mic reads only zeros or noise: check the L/R pin is on GND; try
  I2S_STD_SLOT_RIGHT in main.c; make sure the INMP441 header pins are soldered.
* LED stays dark but the log says it's running: change RGB_LED_GPIO 38 -> 48.
* Grafana says "No data": check mosquitto_sub shows messages, then in influx:
  USE humdb  /  SHOW MEASUREMENTS  /  SELECT * FROM hum_events ORDER BY time DESC LIMIT 5

PRIVACY
-------
The server deletes every clip after processing. Speech and noise clips are never kept;
humming/singing clips are kept only if KEEP_AUDIO=true. Only features and song names
are stored in InfluxDB. Ask anyone who lives with you before running the mic.

EXTERNAL LIBRARIES
------------------
Python: numpy, scipy, librosa (pYIN pitch tracking, STFT, MFCC, DTW), soundfile,
        scikit-learn + joblib (random forest classifier), spotipy (Spotify Web API),
        paho-mqtt, requests, python-dotenv
ESP-IDF: esp_wifi, lwIP sockets, esp-mqtt, I2S standard-mode driver, FreeRTOS,
         espressif/led_strip (component registry)
Services: Mosquitto, Telegraf, InfluxDB 1.x, Grafana, ACRCloud Identification API,
          Spotify Web API (playback state, recently played)

AI TOOL DISCLOSURE
------------------
Initial versions of the code and configs were drafted with Claude (Anthropic). We
reviewed, tested and modified them; each source file notes this in its header.
