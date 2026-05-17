#!/usr/bin/env python3
"""
IMU Data Logger - Enhanced Version
Features:
- Buffer clearing before measurement
- 3-second calibration phase
- Buffer drain monitoring after stop
- Hex → Signed Decimal Conversion (16-bit two's complement)
"""

import serial
import serial.tools.list_ports
import pandas as pd
from datetime import datetime
import threading
import time
import sys
from pathlib import Path


class IMULogger:
    # Buffer threshold - sensor buffer is "empty" when Tag value < this
    BUFFER_EMPTY_THRESHOLD = 6
    # Maximum attempts to clear buffer
    MAX_BUFFER_CLEAR_ATTEMPTS = 5
    # Calibration duration in seconds
    CALIBRATION_DURATION = 3
    # Number of sensors
    NUM_SENSORS = 4

    def __init__(self, port: str, baudrate: int):
        self.port = port
        self.baudrate = baudrate
        self.ser: serial.Serial | None = None
        self.imu_data: list[str] = []
        self.measuring = False
        self.calibrating = False
        self.stop_event = threading.Event()
        self.measurement_count = 0

        # Buffer tracking for each sensor (0-3)
        self.sensor_buffers = {i: False for i in range(self.NUM_SENSORS)}
        self.check_buffer_mode = False

        # Data statistics
        self.line_count = 0
        self.sensor_line_counts = {i: 0 for i in range(self.NUM_SENSORS)}

    def reset_buffer_status(self):
        """Reset buffer tracking for all sensors."""
        self.sensor_buffers = {i: False for i in range(self.NUM_SENSORS)}
        self.sensor_line_counts = {i: 0 for i in range(self.NUM_SENSORS)}
        self.check_buffer_mode = False

    def reset_data(self):
        """Clear collected data and reset counters."""
        self.imu_data.clear()
        self.line_count = 0
        self.sensor_line_counts = {i: 0 for i in range(self.NUM_SENSORS)}

    def check_port_available(self) -> bool:
        """Check if the serial port is available and not in use."""
        try:
            # List all available ports
            available_ports = [p.device for p in serial.tools.list_ports.comports()]

            if self.port not in available_ports:
                print(f"✗ Port {self.port} not found.")
                print(f"  Available ports: {', '.join(available_ports) if available_ports else 'None'}")
                return False

            # Try to open and close quickly to check if in use
            test_ser = serial.Serial(self.port, self.baudrate, timeout=0.1)
            test_ser.close()
            return True

        except serial.SerialException as e:
            if "PermissionError" in str(e) or "Access is denied" in str(e):
                print(f"✗ Port {self.port} is in use by another application.")
            else:
                print(f"✗ Port check failed: {e}")
            return False

    def connect(self) -> bool:
        """Connect to the sensor via serial port."""
        print(f"🔌 Checking port {self.port}...")

        if not self.check_port_available():
            return False

        try:
            self.ser = serial.Serial(
                self.port,
                self.baudrate,
                timeout=0.1,
                write_timeout=1.0
            )
            time.sleep(2)  # Wait for connection to stabilize
            print(f"✓ Connected to {self.port} at {self.baudrate} baud\n")
            return True
        except Exception as e:
            print(f"✗ Connection failed: {e}")
            return False

    def send_command(self, cmd: str) -> bool:
        """Send command to sensor with multiple payload formats."""
        try:
            payloads = [cmd, f"{cmd}\n", f"{cmd}\r\n"]
            for p in payloads:
                self.ser.write(p.encode())
                self.ser.flush()
                time.sleep(0.05)
            return True
        except Exception as e:
            print(f"✗ Command send failed: {e}")
            return False

    def parse_sensor_id(self, sensor_id_hex: str) -> int:
        """Extract sensor index (0-3) from sensor ID hex string."""
        try:
            # Get last 2 hex chars and convert to int, then subtract 1 for 0-based index
            sensor_num = int(sensor_id_hex[-2:], 16) - 1
            if 0 <= sensor_num < self.NUM_SENSORS:
                return sensor_num
            return -1
        except Exception:
            return -1

    def parse_buffer_value(self, line: str) -> tuple[int, int]:
        """
        Parse a data line and extract sensor ID and buffer value.
        Returns: (sensor_id, buffer_value) or (-1, -1) if parsing fails
        """
        try:
            clean_line = line.lstrip(":").strip()
            parts = clean_line.split("\t")

            if len(parts) >= 9:  # Need at least 9 fields (Tag is position 8)
                sensor_id = self.parse_sensor_id(parts[0])
                buffer_value = int(parts[8], 16)  # Tag field contains buffer status
                return sensor_id, buffer_value
            return -1, -1
        except Exception:
            return -1, -1

    def update_buffer_status(self, line: str):
        """Update buffer empty status for a sensor based on parsed line."""
        sensor_id, buffer_value = self.parse_buffer_value(line)

        if sensor_id >= 0:
            self.sensor_line_counts[sensor_id] += 1

            if self.check_buffer_mode:
                if buffer_value < self.BUFFER_EMPTY_THRESHOLD:
                    if not self.sensor_buffers[sensor_id]:
                        self.sensor_buffers[sensor_id] = True
                        print(f"\n  ✓ Sensor {sensor_id + 1} buffer empty (value: {buffer_value})")

    def all_buffers_empty(self) -> bool:
        """Check if all sensor buffers are empty."""
        return all(self.sensor_buffers.values())

    def get_buffer_status_string(self) -> str:
        """Get a visual representation of buffer status."""
        status = []
        for i in range(self.NUM_SENSORS):
            if self.sensor_buffers[i]:
                status.append(f"S{i+1}:✓")
            else:
                status.append(f"S{i+1}:○")
        return " | ".join(status)

    def clear_sensor_buffers(self) -> bool:
        """
        Clear sensor buffers before starting measurement.
        Sends start/stop cycles until all buffers report empty.
        """
        print("\n🔄 Clearing sensor buffers...")
        print("  This ensures no old data corrupts the measurement.\n")

        self.reset_buffer_status()
        self.reset_data()
        self.check_buffer_mode = True

        # Initial start/stop cycle
        print("  Sending initial start command...")
        self.send_command("M")
        time.sleep(2)
        self.send_command("M")  # Send again for reliability
        time.sleep(3)
        print("  Sending stop command...")
        self.send_command("S")
        time.sleep(6)

        # Check if buffers are already empty
        if self.all_buffers_empty():
            print("\n✓ Sensor buffers are already empty!")
            self.check_buffer_mode = False
            self.reset_data()
            return True

        # Retry loop
        for attempt in range(1, self.MAX_BUFFER_CLEAR_ATTEMPTS + 1):
            print(f"\n  Attempt {attempt}/{self.MAX_BUFFER_CLEAR_ATTEMPTS}...")
            print(f"  Status: {self.get_buffer_status_string()}")

            # Start/stop cycle
            self.send_command("M")
            time.sleep(3)
            self.send_command("S")

            # Wait and check for buffer empty
            max_wait_iterations = 10
            for i in range(max_wait_iterations):
                time.sleep(1)
                progress = int((i + 1) / max_wait_iterations * 100)
                print(f"\r  Progress: {progress}% | {self.get_buffer_status_string()}", end="", flush=True)

                if self.all_buffers_empty():
                    print(f"\n\n✓ All sensor buffers cleared on attempt {attempt}!")
                    self.check_buffer_mode = False
                    self.reset_data()
                    return True

            # Check if we're receiving any data at all
            total_lines = sum(self.sensor_line_counts.values())
            if total_lines == 0:
                print("\n\n✗ No data received from sensors!")
                print("  Please check sensor connections and try again.")
                self.check_buffer_mode = False
                return False

        print(f"\n\n⚠ Buffer clearing incomplete after {self.MAX_BUFFER_CLEAR_ATTEMPTS} attempts.")
        print("  Recommendation: Unplug and replug the sensor gateway.")
        self.check_buffer_mode = False
        return False

    def wait_for_buffer_drain(self, recording_duration: float) -> bool:
        """
        Wait for all sensor buffers to drain after stopping measurement.
        """
        print("\n\n⏳ Waiting for sensor buffers to drain...")

        self.reset_buffer_status()
        self.check_buffer_mode = True

        # Calculate max wait time: recording_time * 1.3 + 7 seconds
        max_wait_time = int(recording_duration * 1.3) + 7

        # Track buffer values to detect if no new data is coming
        last_line_counts = dict(self.sensor_line_counts)
        no_new_data_counter = 0

        for second in range(max_wait_time):
            time.sleep(1)

            # Update progress
            print(f"\r  [{second + 1}/{max_wait_time}s] {self.get_buffer_status_string()}", end="", flush=True)

            if self.all_buffers_empty():
                print(f"\n\n✓ All buffers drained successfully!")
                self.check_buffer_mode = False
                return True

            # Check if we're still receiving new data
            current_counts = dict(self.sensor_line_counts)
            if current_counts == last_line_counts:
                no_new_data_counter += 1
                if no_new_data_counter >= 5:
                    print(f"\n\n⚠ No new data received for 5 seconds. Proceeding anyway.")
                    self.check_buffer_mode = False
                    return True
            else:
                no_new_data_counter = 0
                last_line_counts = current_counts

        print(f"\n\n⚠ Buffer drain timeout after {max_wait_time}s. Some data may be incomplete.")
        self.check_buffer_mode = False
        return False

    def run_calibration_phase(self) -> bool:
        """
        Run the calibration phase where vehicle must be stationary.
        """
        print(f"\n{'='*50}")
        print("🚗 CALIBRATION PHASE")
        print(f"{'='*50}")
        print(f"⚠  Keep the vehicle STATIONARY for {self.CALIBRATION_DURATION} seconds!")
        print("   This establishes the baseline sensor readings.\n")

        # Countdown
        for i in range(self.CALIBRATION_DURATION, 0, -1):
            print(f"\r   Starting in {i}...", end="", flush=True)
            time.sleep(1)

        print("\r   Calibration started!    ")

        # Record calibration data
        calibration_start = time.time()
        initial_data_count = len(self.imu_data)

        while time.time() - calibration_start < self.CALIBRATION_DURATION:
            elapsed = time.time() - calibration_start
            remaining = self.CALIBRATION_DURATION - elapsed
            data_collected = len(self.imu_data) - initial_data_count
            print(f"\r   ⏱ {remaining:.1f}s remaining | 📊 {data_collected} samples", end="", flush=True)
            time.sleep(0.1)

        calibration_samples = len(self.imu_data) - initial_data_count
        print(f"\n\n✓ Calibration complete! Collected {calibration_samples} samples.")

        if calibration_samples < 100:
            print("⚠ Warning: Low sample count during calibration.")

        return True

    @staticmethod
    def hex_to_signed_decimal(hex_str: str):
        """Convert 16-bit hex string to signed decimal (two's complement)."""
        try:
            hex_str = hex_str.strip().upper().removeprefix("0X")
            unsigned_val = int(hex_str, 16)
            return unsigned_val - 0x10000 if unsigned_val >= 0x8000 else unsigned_val
        except Exception:
            return hex_str

    @staticmethod
    def is_hex(value: str) -> bool:
        """Check if a string is a valid hexadecimal number."""
        try:
            int(value.strip().removeprefix("0x").removeprefix("0X"), 16)
            return True
        except Exception:
            return False

    @staticmethod
    def clean_for_excel(text: str):
        """Remove non-printable characters for Excel compatibility."""
        return "".join(
            ch for ch in text if ord(ch) >= 32 or ch in "\t\n\r"
        ).strip()

    def read_loop(self):
        """Background thread that continuously reads serial data."""
        imu_count = 0

        while not self.stop_event.is_set():
            try:
                if self.ser and self.ser.in_waiting:
                    line = (
                        self.ser.readline()
                        .decode("utf-8", errors="ignore")
                        .strip()
                    )
                    if not line:
                        continue

                    self.line_count += 1

                    # Update buffer status (for clearing and draining)
                    self.update_buffer_status(line)

                    if self.measuring or self.calibrating:
                        self.imu_data.append(line)
                        imu_count += 1
                        if imu_count % 10 == 0:
                            print(f"\r📊 IMU: {imu_count} lines | {self.get_buffer_status_string()}", end="", flush=True)
                    elif self.line_count % 50 == 0 and not self.check_buffer_mode:
                        print("\r🔋 Battery streaming…", end="", flush=True)

            except Exception:
                pass

            time.sleep(0.01)

    def save_data(self):
        """Parse collected data and save to Excel."""
        if not self.imu_data:
            print("⚠ No IMU data collected.")
            return None

        print(f"\n\n📝 Processing {len(self.imu_data)} lines...")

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

        # Convert to numeric for required columns
        numeric_cols = ["SeqNo", "AccX", "AccY", "AccZ", "GyroX", "GyroY", "GyroZ"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Convert raw acceleration values to m/s²
        # Formula: (raw_value / 16384) * 9.80665
        acc_cols = ["AccX", "AccY", "AccZ"]
        for col in acc_cols:
            df[col] = (df[col] / 16384) * 9.80665

        # Select only the 8 required columns
        df = df[["SensID", "SeqNo", "AccX", "AccY", "AccZ", "GyroX", "GyroY", "GyroZ"]]

        # Create output directory if it doesn't exist
        output_dir = Path.home() / "IMU_Data"
        output_dir.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"imu_data_{timestamp}.xlsx"

        try:
            df.to_excel(output_path, index=False, engine="openpyxl")
            print(f"✅ Saved: {output_path}")
            print(f"   Total rows: {len(df)}")
            print(f"   Columns: SensID, SeqNo, AccX, AccY, AccZ, GyroX, GyroY, GyroZ")
            print(f"   Acceleration values converted to m/s²")

            # Show per-sensor statistics
            if "SensID" in df.columns:
                sensor_counts = df["SensID"].value_counts()
                print(f"   Per-sensor samples: {dict(sensor_counts)}")

            return output_path
        except Exception as e:
            print(f"❌ Excel save failed: {e}")
            return None

    def show_status(self):
        """Display current system status."""
        print(f"\n{'='*50}")
        print("📊 SYSTEM STATUS")
        print(f"{'='*50}")
        print(f"  Port: {self.port}")
        print(f"  Baudrate: {self.baudrate}")
        print(f"  Connected: {'Yes' if self.ser and self.ser.is_open else 'No'}")
        print(f"  Measuring: {'Yes' if self.measuring else 'No'}")
        print(f"  Lines received: {self.line_count}")
        print(f"  Data collected: {len(self.imu_data)} lines")
        print(f"  Buffer status: {self.get_buffer_status_string()}")
        print(f"{'='*50}\n")

    def run(self):
        """Main interactive loop."""
        # Step 1: Connect to sensor
        if not self.connect():
            return

        # Start background reader thread
        reader = threading.Thread(target=self.read_loop, daemon=True)
        reader.start()

        # Step 2: Clear sensor buffers
        print("\n" + "="*50)
        print("SENSOR INITIALIZATION")
        print("="*50)

        buffer_cleared = self.clear_sensor_buffers()
        if not buffer_cleared:
            response = input("\n⚠ Continue anyway? (y/N): ").strip().lower()
            if response != 'y':
                print("Exiting...")
                self.stop_event.set()
                if self.ser:
                    self.ser.close()
                return

        # Step 3: Show success and menu
        print("\n" + "="*50)
        print("✓ SENSOR READY FOR MEASUREMENT")
        print("="*50)
        print("\nCommands:")
        print("  M or Enter → Start measurement (with calibration)")
        print("  S          → Stop measurement")
        print("  R          → Reset/Clear buffers")
        print("  I          → Show status info")
        print("  Q          → Quit")
        print("="*50)

        recording_start_time = None

        while not self.stop_event.is_set():
            try:
                cmd = input("\n👉 ").strip().lower()

                if cmd in ("m", ""):
                    # If already measuring, stop first
                    if self.measuring:
                        self.send_command("S")
                        self.measuring = False
                        if recording_start_time:
                            duration = time.time() - recording_start_time
                            self.wait_for_buffer_drain(duration)
                        self.save_data()

                    # Clear and prepare for new measurement
                    self.reset_data()
                    self.reset_buffer_status()

                    # Send start command
                    self.send_command("M")
                    self.calibrating = True
                    self.measurement_count += 1

                    print(f"\n🟢 Measurement #{self.measurement_count}")

                    # Step 5: Run calibration phase
                    self.run_calibration_phase()
                    self.calibrating = False

                    # Step 6: Main recording phase
                    print(f"\n{'='*50}")
                    print("🚗 RECORDING PHASE")
                    print(f"{'='*50}")
                    print("   You can now move the vehicle.")
                    print("   Press 'S' to stop recording when done.\n")

                    self.measuring = True
                    recording_start_time = time.time()

                elif cmd == "s":
                    if self.measuring or self.calibrating:
                        # Step 7: Stop and wait for buffer drain
                        self.send_command("S")
                        self.measuring = False
                        self.calibrating = False

                        if recording_start_time:
                            duration = time.time() - recording_start_time
                            print(f"\n⏱ Recording duration: {duration:.1f} seconds")
                            self.wait_for_buffer_drain(duration)

                        self.save_data()
                        recording_start_time = None
                    else:
                        print("⚠ Not currently measuring.")

                elif cmd == "r":
                    # Reset/clear buffers
                    if self.measuring:
                        print("⚠ Stop measurement first (press S)")
                    else:
                        self.clear_sensor_buffers()

                elif cmd == "i":
                    self.show_status()

                elif cmd == "q":
                    if self.measuring:
                        self.send_command("S")
                        self.measuring = False
                    self.stop_event.set()

                else:
                    print("Use M | S | R | I | Q")

            except KeyboardInterrupt:
                print("\n\n⚠ Interrupted!")
                if self.measuring:
                    self.send_command("S")
                    self.measuring = False
                self.stop_event.set()

        if self.ser:
            self.ser.close()
        print("\n✓ Session ended")


def main():
    print("="*50)
    print("IMU Data Logger - Enhanced Version")
    print("="*50)

    if len(sys.argv) < 2:
        # List available ports
        ports = serial.tools.list_ports.comports()
        print("\nAvailable serial ports:")
        for p in ports:
            print(f"  {p.device}: {p.description}")
        print(f"\nUsage: python {sys.argv[0]} <port> [baudrate]")
        print(f"Example: python {sys.argv[0]} /dev/ttyUSB0 115200")
        sys.exit(1)

    port = sys.argv[1]
    baudrate = int(sys.argv[2]) if len(sys.argv) > 2 else 115200

    logger = IMULogger(port, baudrate)
    logger.run()


if __name__ == "__main__":
    main()
