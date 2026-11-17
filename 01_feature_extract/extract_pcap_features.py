import argparse
import csv
import logging
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple
from scapy.all import rdpcap
from scapy.layers.inet import IP, TCP, UDP

LOGGER = logging.getLogger(__name__)
PCAP_EXTENSIONS = {".pcap", ".pcapng", ".cap"}
MAX_PACKETS = 100
MAX_PAYLOAD_BYTES = 200
CSV_COLUMNS = ["label", "file_name", "udps.bi_flow_pkt_direction","udps.bi_pkt_size", "udps.bi_payload_hex", "packet_num","packet_size_with_dir"]


LABEL_MAPPING = {
    "FTP-BruteForce": "BruteForce-FTP",
    "SSH-Bruteforce": "BruteForce-SSH",
    "Brute-Force--Web": "BruteForce-Web",
    "Brute-Force--XSS": "BruteForce-XSS",
    "SQL-Injection": "SQL-Injection",
    "DoS-GoldenEye": "DoS-GoldenEye",
    "DoS-Hulk": "DoS-Hulk",
    "DoS-Slowloris": "DoS-Slowloris",
    "DoS-SlowHTTPTest": "DoS-SlowHTTPTest",
    "DDoS-attacks-LOIC-HTTP": "DDoS-LOIC-HTTP",
    "DDoS-LOIC-UDP": "DDoS-LOIC-UDP",
    "DDOS-LOIC-UDP": "DDoS-LOIC-UDP",
    "DDOS-HOIC": "DDoS-HOIC",
    "Infiltration": "Infiltration",
    "Bot": "Botnet",
    "benign": "Benign",
    "Benign": "Benign",
} # For CICIDS2018 & CICIDS2017 Dataset


def normalize_label(folder_name: str) -> str:
    if folder_name not in LABEL_MAPPING:
        LOGGER.warning("Unrecognized class directory '%s'; using the directory name.", folder_name)
    return LABEL_MAPPING.get(folder_name, folder_name)


def extract_pcap_features(pcap_path: Path) -> Optional[Tuple[str, str, List[str]]]:
    try:
        packets = rdpcap(str(pcap_path))
    except Exception as exc:
        LOGGER.warning("Failed to read '%s': %s", pcap_path, exc)
        return None

    directions: List[str] = []
    sizes: List[str] = []
    payloads: List[str] = []
    src_ip_first = None

    for pkt in packets:
        if not pkt.haslayer(IP):
            continue
        ip_layer = pkt[IP]
        if src_ip_first is None:
            src_ip_first = ip_layer.src
        direction = 1 if ip_layer.src == src_ip_first else 0

        if pkt.haslayer(TCP):
            transport_layer = pkt[TCP]
        elif pkt.haslayer(UDP):
            transport_layer = pkt[UDP]
        else:
            continue

        payload = bytes(transport_layer.payload)
        payload_hex = "" if not payload else "".join(f"{byte:02x}" for byte in payload[:MAX_PAYLOAD_BYTES])
        directions.append(str(direction))
        sizes.append(str(ip_layer.len))
        payloads.append(payload_hex)
        if len(payloads) >= MAX_PACKETS:
            break

    if not directions:
        return None
    return " ".join(directions), " ".join(sizes), payloads

def compute_packet_size_with_dir(direction_str: str, size_str: str) -> str:
    """Assign a positive or negative sign to each packet size by direction."""
    dir_array = [int(x) for x in direction_str.split()]
    size_array = [int(x) for x in size_str.split()]
    adjusted_sizes = [s if d == 1 else -s for s, d in zip(size_array, dir_array)]
    return " ".join(str(x) for x in adjusted_sizes)


def extract_all_features(input_dir: Path, output_csv: Path) -> int:
    input_dir = Path(input_dir)
    output_csv = Path(output_csv)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")

    class_dirs = sorted((p for p in input_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
    if not class_dirs:
        LOGGER.warning("No class subdirectories found in %s", input_dir)
        return 0

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    per_class = Counter()
    processed = 0
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output_csv.parent,prefix=f".{output_csv.name}.", suffix=".tmp", delete=False,) as handle:
            temporary_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            LOGGER.info("Found %d class directories", len(class_dirs))
            for class_dir in class_dirs:
                label = normalize_label(class_dir.name)
                pcap_files = sorted((p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in PCAP_EXTENSIONS),key=lambda p: p.name,)
                LOGGER.info("Class %s -> %s: %d PCAP files", class_dir.name, label, len(pcap_files))
                kept = 0
                for index, pcap_path in enumerate(pcap_files, start=1):
                    processed += 1
                    result = extract_pcap_features(pcap_path)
                    if result is not None:
                        direction_str, size_str, payload_list = result
                        writer.writerow({
                            "label": label,
                            "file_name": pcap_path.name,
                            "udps.bi_flow_pkt_direction": direction_str,
                            "udps.bi_pkt_size": size_str,
                            "udps.bi_payload_hex": str(payload_list),
                            "packet_num": len(payload_list),
                            "packet_size_with_dir": compute_packet_size_with_dir(direction_str, size_str),
                        })
                        per_class[label] += 1
                        kept += 1
                    if index % 100 == 0 or index == len(pcap_files):
                        LOGGER.info("  %s: %d/%d processed, %d retained", class_dir.name, index, len(pcap_files), kept)

        total = sum(per_class.values())
        if total == 0:
            LOGGER.warning("No valid PCAP files found; output CSV was not created.")
            return 0
        os.replace(temporary_path, output_csv)
        LOGGER.info("Saved %d rows from %d PCAP files to %s", total, processed, output_csv)
        for label, count in sorted(per_class.items()):
            LOGGER.info("  %-24s %d samples", label, count)
        return total
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract packet direction, IP length, payload hex, and packet count from class-organized PCAPs.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Root directory containing one subdirectory per class.")
    parser.add_argument("--output-csv", type=Path, required=True, help="Path of the combined output CSV file.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    if not args.input_dir.expanduser().is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    extract_all_features(args.input_dir.expanduser(), args.output_csv.expanduser())

if __name__ == "__main__":
    main()
