"""The 40 Quick, Draw! categories this project learns.

English names are the official dataset file names. Korean labels are what the
site and the game show. Class index is the position in CATEGORIES.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Category:
    en: str
    ko: str

    @property
    def slug(self) -> str:
        return self.en.replace(" ", "-")


# Alphabetical by the English dataset name so the index never drifts silently.
CATEGORIES: tuple[Category, ...] = (
    Category("airplane", "비행기"),
    Category("apple", "사과"),
    Category("banana", "바나나"),
    Category("bicycle", "자전거"),
    Category("bird", "새"),
    Category("book", "책"),
    Category("butterfly", "나비"),
    Category("cake", "케이크"),
    Category("car", "자동차"),
    Category("cat", "고양이"),
    Category("clock", "시계"),
    Category("cloud", "구름"),
    Category("crown", "왕관"),
    Category("cup", "컵"),
    Category("dog", "개"),
    Category("donut", "도넛"),
    Category("elephant", "코끼리"),
    Category("fish", "물고기"),
    Category("flower", "꽃"),
    Category("guitar", "기타"),
    Category("house", "집"),
    Category("ice cream", "아이스크림"),
    Category("key", "열쇠"),
    Category("ladder", "사다리"),
    Category("lightning", "번개"),
    Category("moon", "달"),
    Category("mountain", "산"),
    Category("mushroom", "버섯"),
    Category("penguin", "펭귄"),
    Category("pizza", "피자"),
    Category("rainbow", "무지개"),
    Category("scissors", "가위"),
    Category("smiley face", "웃는 얼굴"),
    Category("snake", "뱀"),
    Category("snowman", "눈사람"),
    Category("star", "별"),
    Category("strawberry", "딸기"),
    Category("sun", "태양"),
    Category("tree", "나무"),
    Category("umbrella", "우산"),
)


def labels_payload() -> dict[str, object]:
    return {
        "input_size": 28,
        "ink": "high",
        "normalize": "divide_by_255",
        "input_name": "input",
        "outputs": ["logits", "conv1"],
        "classes": [
            {"index": index, "slug": category.slug, "en": category.en, "ko": category.ko}
            for index, category in enumerate(CATEGORIES)
        ],
    }


def write_labels(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(labels_payload(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Write labels.json for the web app.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT.parent / "web" / "public" / "labels.json",
    )
    args = parser.parse_args()
    write_labels(args.out)
    print(f"wrote {len(CATEGORIES)} classes to {args.out}")


if __name__ == "__main__":
    main()
