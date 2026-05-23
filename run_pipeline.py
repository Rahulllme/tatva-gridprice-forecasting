import argparse
from pathlib import Path

from src.mcp_pipeline import config_from_dict, parse_args, run_pipeline


def _strip_inline_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_scalar(value: str) -> object:
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none"}:
        return None
    try:
        if "." in value or "e" in lowered:
            return float(value)
        return int(value)
    except ValueError:
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            return value[1:-1]
        return value


def _parse_value(value: str) -> object:
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        return _parse_inline_list(value)
    return _parse_scalar(value)


def _parse_inline_list(value: str) -> list:
    inner = value.strip()[1:-1].strip()
    if not inner:
        return []
    return [_parse_value(item.strip()) for item in inner.split(",")]


def _load_simple_yaml(path: Path) -> dict:
    data: dict = {}
    current_section: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        cleaned = _strip_inline_comment(raw_line)
        line = cleaned.strip()
        if not line or line.startswith("#"):
            continue
        if cleaned.lstrip() != cleaned and current_section:
            key, value = line.split(":", 1)
            data[current_section][key.strip()] = _parse_value(value)
            continue
        if line.endswith(":"):
            current_section = line[:-1].strip()
            data[current_section] = {}
            continue
        key, value = line.split(":", 1)
        data[key.strip()] = _parse_value(value)
    return data


def load_config(path: Path) -> dict:
    try:
        import yaml  # type: ignore

        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except ImportError:
        return _load_simple_yaml(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MCP pipeline", add_help=False)
    parser.add_argument("--config", help="Path to YAML config file")
    args, _ = parser.parse_known_args()

    if args.config:
        config_path = Path(args.config)
        config_data = load_config(config_path)
        run_pipeline(config_from_dict(config_data))
        return

    run_pipeline(parse_args())


if __name__ == "__main__":
    main()
