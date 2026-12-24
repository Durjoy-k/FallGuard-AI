/*
 * ESP32 Wi-Fi + USB Serial Fall Detection Alarm
 * Hardware:
 *   - Passive Buzzer (+) -> GPIO 18 (D18), (-) -> GND
 *   - Red LED (+) -> 220 ohm Resistor -> GPIO 19 (D19), (-) -> GND
 *
 * Instructions:
 *   1. Enter your Wi-Fi Name (SSID) and Password below (same network as your PC).
 *   2. Upload to ESP32 Dev Module.
 *   3. Open Serial Monitor (115200 baud) to see the ESP32 IP Address.
 *   4. Enter that IP Address in the Python Dashboard bottom bar!
 *   (Once uploaded, you can unplug from PC and power it from any 5V phone charger.)
 */

#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>

// ====== CHANGE THESE TO YOUR WI-FI NAME & PASSWORD ======
const char* WIFI_SSID = "YOUR_WIFI_SSID";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";
// =======================================================

#define BUZZER_PIN 18
#define LED_PIN    19

WebServer server(80);

bool alarmActive = false;
unsigned long alarmStartTime = 0;
unsigned long lastBlinkTime = 0;
bool blinkState = false;
const unsigned long ALARM_DURATION_MS = 4000; // Beep & flash for 4 seconds

void startAlarm() {
  alarmActive = true;
  alarmStartTime = millis();
  lastBlinkTime = 0;
}

void stopAlarm() {
  alarmActive = false;
  blinkState = false;
  digitalWrite(LED_PIN, LOW);
  noTone(BUZZER_PIN);
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  stopAlarm();

  Serial.println();
  Serial.println("========================================");
  Serial.println("ESP32 Fall Detection Alarm Starting...");
  Serial.print("Connecting to Wi-Fi: ");
  Serial.println(WIFI_SSID);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  int tries = 0;
  while (WiFi.status() != WL_CONNECTED && tries < 40) {
    delay(500);
    Serial.print(".");
    // Slow LED blink while connecting to Wi-Fi
    digitalWrite(LED_PIN, tries % 2 == 0 ? HIGH : LOW);
    tries++;
  }
  digitalWrite(LED_PIN, LOW);
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("✅ Wi-Fi Connected!");
    Serial.print("👉 ESP32 IP Address: ");
    Serial.println(WiFi.localIP());
    if (MDNS.begin("esp32-alarm")) {
      Serial.println("👉 Hostname: http://esp32-alarm.local");
    }
    Serial.println("Python Dashboard can auto-find this ESP32!");

    // Short double-beep to confirm Wi-Fi is online (useful on charger power)
    for (int i = 0; i < 2; i++) {
      digitalWrite(LED_PIN, HIGH);
      tone(BUZZER_PIN, 2200);
      delay(100);
      digitalWrite(LED_PIN, LOW);
      noTone(BUZZER_PIN);
      delay(100);
    }
  } else {
    Serial.println("⚠️ Wi-Fi failed! Check SSID/Password (USB Serial still works).");
  }

  // HTTP Routes for Python Dashboard
  server.on("/", []() {
    server.send(200, "text/plain", "ESP32_FALL_ALARM_OK");
  });

  server.on("/fall", []() {
    Serial.println("🚨 FALL SIGNAL RECEIVED VIA WI-FI!");
    startAlarm();
    server.send(200, "text/plain", "ALARM_TRIGGERED");
  });

  server.on("/reset", []() {
    Serial.println("🔇 ALARM RESET VIA WI-FI");
    stopAlarm();
    server.send(200, "text/plain", "ALARM_RESET");
  });

  server.begin();
  Serial.println("HTTP Server Ready!");
}

void loop() {
  server.handleClient();

  // Also support USB Serial commands as fallback
  if (Serial.available()) {
    char cmd = Serial.read();
    if (cmd == 'F') {
      Serial.println("🚨 FALL SIGNAL RECEIVED VIA USB!");
      startAlarm();
    } else if (cmd == 'R') {
      stopAlarm();
    }
  }

  // Non-blocking siren beep + LED flash so Wi-Fi stays responsive
  if (alarmActive) {
    unsigned long now = millis();
    if (now - alarmStartTime >= ALARM_DURATION_MS) {
      stopAlarm();
    } else if (now - lastBlinkTime >= 150) {
      lastBlinkTime = now;
      blinkState = !blinkState;
      if (blinkState) {
        digitalWrite(LED_PIN, HIGH);
        tone(BUZZER_PIN, 2800);
      } else {
        digitalWrite(LED_PIN, LOW);
        noTone(BUZZER_PIN);
      }
    }
  }
}
