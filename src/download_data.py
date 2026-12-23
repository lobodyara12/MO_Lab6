"""Подготовить локальную копию точной версии из комплекта ЛР6."""
import argparse
import hashlib
from pathlib import Path

FILE = "taxi_data.csv"
SHA256 = "e61628f67b5e1d05f2921a92ee01c21f8178362e938b33c5ebc29643bafc48a0"
DEST = Path(__file__).resolve().parents[1] / "data" / FILE


def install(path):
    data = path.read_bytes()
    if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != SHA256:
        raise ValueError("Версия файла отличается от экземпляра из ЛР6")
    if not DEST.exists():
        DEST.write_bytes(data)
    elif data.replace(b"\r\n", b"\n") != DEST.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("В data уже есть другой файл. Сохраните его отдельно.")
    print("Проверено", FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["V2"], required=True)
    parser.add_argument("--source", type=Path, help="Путь к CSV из приложения к ЛР6")
    args = parser.parse_args()
    source = args.source or (DEST if DEST.exists() else Path.home() / "Downloads" / FILE)
    if not source.is_file():
        parser.error("Скачайте CSV по инструкции data/README.md и укажите --source")
    install(source)
