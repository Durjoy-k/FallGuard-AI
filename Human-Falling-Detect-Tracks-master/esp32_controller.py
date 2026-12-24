import json
import os
import socket
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False

try:
    import winsound
    WINSOUND_AVAILABLE = True
except ImportError:
    WINSOUND_AVAILABLE = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class ESP32Controller:
    """Manages Wi-Fi (HTTP) and USB Serial buzzer/LED commands for the ESP32."""

    CONFIG_FILE = os.path.join(BASE_DIR, 'esp32_config.json')

    def __init__(self, baudrate=115200, preferred_port=None):
        self.baudrate = baudrate
        self.preferred_port = preferred_port
        self.ser = None
        self.port_name = None
        self.wifi_ip = self._load_saved_ip()
        self.wifi_connected = False
        self.scanning = False
        self.status_msg = "Offline"
        self.lock = threading.Lock()
        self.last_alert_sent = 0.0

    def _load_saved_ip(self):
        try:
            if os.path.isfile(self.CONFIG_FILE):
                with open(self.CONFIG_FILE, 'r', encoding='utf-8') as f:
                    return json.load(f).get('wifi_ip', '').strip()
        except Exception:
            pass
        return ''

    def _save_ip(self, ip):
        try:
            with open(self.CONFIG_FILE, 'w', encoding='utf-8') as f:
                json.dump({'wifi_ip': ip}, f)
        except Exception:
            pass

    def connect_wifi(self, ip_address, on_done=None):
        """Verify ESP32 Wi-Fi server in a background thread."""
        ip = ip_address.strip().replace('http://', '').replace('/', '')
        self.wifi_ip = ip
        if not ip:
            self.wifi_connected = False
            self.status_msg = "Enter ESP32 IP"
            if on_done:
                on_done(False)
            return

        self._save_ip(ip)
        self.status_msg = f"Checking {ip}..."

        def _probe():
            ok = False
            try:
                with urllib.request.urlopen(f"http://{ip}/", timeout=1.5) as resp:
                    if resp.status == 200:
                        ok = True
            except Exception:
                ok = False

            self.wifi_connected = ok
            self.status_msg = f"Wi-Fi: {ip}" if ok else f"Wi-Fi Failed ({ip})"
            if on_done:
                on_done(ok)

        threading.Thread(target=_probe, daemon=True).start()

    def _get_local_prefixes(self):
        """Return unique /24 subnet prefixes (e.g. '192.168.43') for active local interfaces."""
        prefixes = []
        try:
            hostname = socket.gethostname()
            for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
                ip = info[4][0]
                if not ip.startswith('127.') and not ip.startswith('169.254.'):
                    prefix = '.'.join(ip.split('.')[:3])
                    if prefix not in prefixes:
                        prefixes.append(prefix)
        except Exception:
            pass
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(('8.8.8.8', 80))
            ip = s.getsockname()[0]
            s.close()
            if not ip.startswith('127.'):
                prefix = '.'.join(ip.split('.')[:3])
                if prefix not in prefixes:
                    prefixes.insert(0, prefix)
        except Exception:
            pass
        return prefixes

    def _check_esp32_host(self, host):
        """Fast TCP port-80 check + HTTP verify for ESP32_FALL_ALARM_OK."""
        try:
            with socket.create_connection((host, 80), timeout=0.25):
                pass
            with urllib.request.urlopen(f"http://{host}/", timeout=0.8) as resp:
                if resp.status == 200 and b"ESP32_FALL_ALARM_OK" in resp.read(64):
                    return host
        except Exception:
            pass
        return None

    def auto_discover_wifi(self, on_done=None):
        """Scan local Wi-Fi / hotspot subnet in background to find ESP32 automatically."""
        if self.scanning:
            return
        self.scanning = True
        self.status_msg = "Scanning Wi-Fi..."

        def _scan():
            found_ip = None
            try:
                candidates = []
                if self.wifi_ip:
                    candidates.append(self.wifi_ip)
                candidates.append('esp32-alarm.local')
                for host in candidates:
                    res = self._check_esp32_host(host)
                    if res:
                        found_ip = res
                        break

                if not found_ip:
                    prefixes = self._get_local_prefixes()
                    targets = [f"{p}.{i}" for p in prefixes for i in range(1, 255)]
                    if targets:
                        with ThreadPoolExecutor(max_workers=64) as pool:
                            futures = [pool.submit(self._check_esp32_host, t) for t in targets]
                            for fut in as_completed(futures):
                                res = fut.result()
                                if res:
                                    found_ip = res
                                    break
            finally:
                self.scanning = False

            if found_ip:
                self.wifi_ip = found_ip
                self.wifi_connected = True
                self.status_msg = f"Wi-Fi: {found_ip}"
                self._save_ip(found_ip)
            else:
                self.wifi_connected = False
                self.status_msg = f"USB: {self.port_name}" if self.is_usb_connected() else "Not found on Wi-Fi"

            if on_done:
                on_done(found_ip)

        threading.Thread(target=_scan, daemon=True).start()

    def _send_wifi_async(self, endpoint):
        ip = self.wifi_ip
        if not ip:
            return

        def _req():
            try:
                with urllib.request.urlopen(f"http://{ip}/{endpoint}", timeout=1.5) as resp:
                    if resp.status == 200:
                        self.wifi_connected = True
            except Exception:
                self.wifi_connected = False
                self.status_msg = f"Wi-Fi Lost ({ip})"

        threading.Thread(target=_req, daemon=True).start()

    def find_esp32_port(self):
        if not SERIAL_AVAILABLE:
            return None
        ports = list(serial.tools.list_ports.comports())
        if self.preferred_port:
            for p in ports:
                if p.device.upper() == self.preferred_port.upper():
                    return p.device
        keywords = ('CP210', 'SILICON LABS', 'CH340', 'CH341', 'FTDI', 'USB-SERIAL', 'UART')
        for p in ports:
            desc = f"{p.description or ''} {p.manufacturer or ''} {p.hwid or ''}".upper()
            if any(k in desc for k in keywords):
                return p.device
        return None

    def connect_usb(self):
        """Connect USB Serial if available without disturbing an open USB connection."""
        with self.lock:
            if self.is_usb_connected():
                return True
            self._close_unlocked()
            if SERIAL_AVAILABLE:
                port = self.find_esp32_port()
                if port:
                    try:
                        self.ser = serial.Serial(port, self.baudrate, timeout=0.5, write_timeout=0.5)
                        self.port_name = port
                        self.status_msg = f"USB: {port}"
                        return True
                    except Exception as e:
                        err = str(e)
                        self.status_msg = f"{port} Busy" if ("PermissionError" in err or "Access is denied" in err) else f"Error: {port}"
                        self.ser = None
                        self.port_name = None
        return False

    def connect(self):
        """Connect USB Serial if available, and probe saved Wi-Fi IP if set."""
        self.connect_usb()
        if self.wifi_ip:
            self.connect_wifi(self.wifi_ip)
        elif not self.is_usb_connected():
            self.status_msg = "Offline"
        return self.is_connected()

    def _close_unlocked(self):
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None
        self.port_name = None

    def disconnect(self):
        with self.lock:
            self._close_unlocked()
            self.wifi_connected = False
            self.status_msg = "Offline"

    def is_usb_connected(self):
        return self.ser is not None and self.ser.is_open

    def is_connected(self):
        return self.wifi_connected or self.is_usb_connected()

    def connection_label(self):
        if self.wifi_connected:
            return f"Wi-Fi ({self.wifi_ip})"
        if self.is_usb_connected():
            return f"USB ({self.port_name})"
        return self.status_msg

    def send_command(self, cmd_byte):
        with self.lock:
            if self.ser is None or not self.ser.is_open:
                return False
            try:
                self.ser.write(cmd_byte)
                self.ser.flush()
                return True
            except Exception:
                self._close_unlocked()
                if not self.wifi_connected:
                    self.status_msg = "Disconnected"
                return False

    def trigger_alarm(self, cooldown=6.0, allow_pc_beep=True):
        """Send alert over Wi-Fi (and USB if connected). Falls back to PC beep if offline."""
        now = time.time()
        if now - self.last_alert_sent < cooldown:
            return False
        self.last_alert_sent = now

        sent = False
        if self.wifi_ip and self.wifi_connected:
            self._send_wifi_async("fall")
            sent = True
        if self.send_command(b'F'):
            sent = True

        if not sent and allow_pc_beep and WINSOUND_AVAILABLE:
            def _beep():
                try:
                    for _ in range(3):
                        winsound.Beep(2400, 180)
                        time.sleep(0.08)
                except Exception:
                    pass
            threading.Thread(target=_beep, daemon=True).start()
        return sent

    def reset_alarm(self):
        self.last_alert_sent = 0.0
        if self.wifi_ip and self.wifi_connected:
            self._send_wifi_async("reset")
        return self.send_command(b'R')
