"""首页外观与独立的本机界面偏好。"""
from dataclasses import dataclass
import json
from pathlib import Path

from .safeio import atomic_write_text


@dataclass(frozen=True)
class Appearance:
    label: str
    background: str
    panel: str
    tile: str
    text: str
    muted: str
    border: str
    accent: str
    accent_hover: str
    hover: str
    log_bg: str
    log_text: str
    tile_height: int = 2
    gap: int = 3
    outline: bool = True


APPEARANCES = {
    "ocean": Appearance("海蓝", "#e7eef9", "#f5f9ff", "#eff5fe", "#172b46", "#3f5470", "#a9bedb",
                        "#164e96", "#1d60ac", "#dbe9fb", "#162841", "#d9e7fc", gap=4),
    "day": Appearance("日间白", "#f5f5f1", "#ffffff", "#fcfcf9", "#242722", "#50574e", "#c9cec5",
                      "#304737", "#3d5947", "#e7ece4", "#27312b", "#e3ede4"),
    "night": Appearance("夜间黑", "#13171e", "#1d232d", "#273141", "#e9edf4", "#bac5d5", "#465368",
                        "#345b92", "#3f69a4", "#354256", "#10141b", "#d4e1f5", outline=False),
    "pine": Appearance("松林绿", "#dfeee5", "#f4fbf6", "#e7f4ec", "#1c342a", "#3f5b4f", "#9fbdac",
                       "#236044", "#2b6d4e", "#d0e8d9", "#1b3228", "#d6efe0", gap=5, outline=False),
    "apricot": Appearance("暖杏", "#f4e6d8", "#fff6ec", "#fbefe0", "#3d2c21", "#69503d", "#ceb39a",
                          "#874723", "#995429", "#f0d9c1", "#372821", "#f6e3d1", gap=5),
    "iris": Appearance("雾紫", "#ebe6f5", "#f9f5ff", "#f1ebfa", "#2e2343", "#55476c", "#b9a8d0",
                       "#5c4084", "#6a4c94", "#e4d8f4", "#292139", "#ecdefb", tile_height=1, gap=4, outline=False),
}
DEFAULT_APPEARANCE = "ocean"
PREFERENCE_PATH = Path("data/app/home_appearance.json")


def load_appearance(project_root: Path) -> str:
    try:
        value = json.loads((project_root / PREFERENCE_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return DEFAULT_APPEARANCE
    return value if isinstance(value, str) and value in APPEARANCES else DEFAULT_APPEARANCE


def save_appearance(project_root: Path, name: str) -> None:
    atomic_write_text(project_root / PREFERENCE_PATH, json.dumps(name) + "\n")
