#!/usr/bin/env python3
"""
IMU Data Logger - Python 3.13 Compatible
Hex → Signed Decimal Conversion (16-bit two's complement)
"""

import serial
import pandas as pd
from datetime import datetime
import threading
import time
import sys
from pathlib import Path


class IMULogger:
    def __init__(self, port: str, baudrate: int):
        self.port = port
        self.baudrate = baudrate
        self.ser: serial.Serial | None = None
        self.imu_data: list[str] = []
        self.measuring = False
        self.stop_event = threading.Event()
        self.measurement_count = 0

    def connect(self) -> bool:
        try:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=0.1)
            time.sleep(2)
            print(f"✓ Connected to {self.port} at {self.baudrate} baud\n")
            return True
        except Exception as e:
            print(f"✗ Connection failed: {e}")
            return False

    def send_command(self, cmd: str) -> bool:
        try:
            payloads = [cmd, f"{cmd}\n", f"{cmd}\r\n"]
            for p in payloads:
                self.ser.write(p.encode())
                self.ser.flush()
                time.sleep(0.05)
            return True
        except Exception:
            return False

    @staticmethod
    def hex_to_signed_decimal(hex_str: str):
        try:
            hex_str = hex_str.strip().upper().removeprefix("0X")
            unsigned_val = int(hex_str, 16)
            return unsigned_val - 0x10000 if unsigned_val >= 0x8000 else unsigned_val
        except Exception:
            return hex_str

    @staticmethod
    def is_hex(value: str) -> bool:
        try:
            int(value.strip().removeprefix("0x"), 16)
            return True
        except Exception:
            return False

    @staticmethod
    def clean_for_excel(text: str):
        return "".join(
            ch for ch in text if ord(ch) >= 32 or ch in "\t\n\r"
        ).strip()

    def read_loop(self):
        line_count = 0
        imu_count = 0

        while not self.stop_event.is_set():
            try:
                if self.ser.in_waiting:
                    line = (
                        self.ser.readline()
                        .decode("utf-8", errors="ignore")
                        .strip()
                    )
                    if not line:
                        continue

                    line_count += 1

                    if self.measuring:
                        self.imu_data.append(line)
                        imu_count += 1
                        if imu_count % 10 == 0:
                            print(f"\r📊 IMU: {imu_count} lines", end="", flush=True)
                    elif line_count % 50 == 0:
                        print("\r🔋 Battery streaming…", end="", flush=True)

            except Exception:
                pass

            time.sleep(0.01)

    def save_data(self):
        if not self.imu_data:
            print("⚠ No IMU data collected.")
            return None

        parsed = []

        for line in self.imu_data:
            clean_line = self.clean_for_excel(line).lstrip(":")
            parts = clean_line.split("\t")

            converted = []
            for p in parts:
                p = p.strip()
                if not p:
                    continue
                if self.is_hex(p):
                    converted.append(str(self.hex_to_signed_decimal(p)))
                else:
                    converted.append(p)

            while len(converted) < 11:
                converted.append("")
            parsed.append(converted[:11])

        df = pd.DataFrame(
            parsed,
            columns=[
                "SensID", "SeqNo", "AccX", "AccY", "AccZ",
                "GyroX", "GyroY", "GyroZ", "Tag", "RSSI", "LQI"
            ]
        ).dropna(how="all")

        numeric_cols = [
            "SeqNo", "AccX", "AccY", "AccZ",
            "GyroX", "GyroY", "GyroZ", "RSSI", "LQI"
        ]

        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = "C:/Users/ormo1/Documents/Sensors-data/Data_acquisition/msa1_data/" + f"imu_data_{timestamp}.xlsx"

        try:
            df.to_excel(output_path, index=False, engine="openpyxl")
            print(f"\n✅ Saved: {output_path}")
            return output_path
        except Exception as e:
            print(f"❌ Excel save failed: {e}")
            return None

    def run(self):
        if not self.connect():
            return

        reader = threading.Thread(target=self.read_loop, daemon=True)
        reader.start()

        print("\nM → Start | S → Stop | Q → Quit")

        while not self.stop_event.is_set():
            try:
                cmd = input("\n👉 ").strip().lower()

                if cmd in ("m", ""):
                    if self.measuring:
                        self.send_command("S")
                        self.save_data()

                    self.imu_data.clear()
                    self.send_command("M")
                    self.measuring = True
                    self.measurement_count += 1
                    print(f"🟢 Measurement #{self.measurement_count} started")

                elif cmd == "s":
                    if self.measuring:
                        self.send_command("S")
                        self.measuring = False
                        self.save_data()

                elif cmd == "q":
                    self.stop_event.set()

                else:
                    print("Use M | S | Q")

            except KeyboardInterrupt:
                self.stop_event.set()

        if self.ser:
            self.ser.close()
        print("\n✓ Session ended")


def main():
    if len(sys.argv) < 2:
        print("Usage: python imu.py <port> [baudrate]")
        sys.exit(1)

    port = sys.argv[1]
    baudrate = int(sys.argv[2]) if len(sys.argv) > 2 else 115200

    logger = IMULogger(port, baudrate)
    logger.run()


if __name__ == "__main__":
    main()
