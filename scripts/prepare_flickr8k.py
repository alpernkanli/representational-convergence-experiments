"""Create an explicit paired-order manifest from the Flickr8k token file."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, help="directory containing Flickr8k images")
    parser.add_argument(
        "--captions",
        required=True,
        help="classic Flickr8k.token.txt file: image.jpg#caption_id<TAB>caption",
    )
    parser.add_argument("--captions-per-image", type=int, default=5)
    parser.add_argument("--output-dir", default="outputs/cave_data")
    args = parser.parse_args()

    images_dir = Path(args.images).resolve()
    groups: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for line_no, raw in enumerate(Path(args.captions).read_text().splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            key, caption = raw.split("\t", 1)
            filename, caption_id = key.rsplit("#", 1)
            groups[filename].append((int(caption_id), caption.strip()))
        except ValueError as exc:
            raise SystemExit(f"invalid caption row {line_no}: {raw[:100]}") from exc

    valid = []
    for filename in sorted(groups):
        ordered = sorted(groups[filename])
        image_path = images_dir / filename
        if not image_path.exists():
            raise SystemExit(f"caption file references missing image: {image_path}")
        if len(ordered) != args.captions_per_image:
            raise SystemExit(
                f"{filename}: expected {args.captions_per_image} captions, got {len(ordered)}"
            )
        valid.append((image_path, filename, ordered))
    if not valid:
        raise SystemExit("no paired Flickr8k rows found")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_manifest = output_dir / "image_manifest.txt"
    captions_path = output_dir / "captions.txt"
    pairs_path = output_dir / "pairs.csv"
    image_manifest.write_text("\n".join(str(row[0]) for row in valid) + "\n")
    captions_path.write_text(
        "\n".join(caption for _, _, rows in valid for _, caption in rows) + "\n"
    )
    with pairs_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["image_index", "caption_index", "caption_id", "image_filename", "caption"]
        )
        caption_index = 0
        for image_index, (_, filename, rows) in enumerate(valid):
            for caption_id, caption in rows:
                writer.writerow(
                    [image_index, caption_index, caption_id, filename, caption]
                )
                caption_index += 1

    print(f"Wrote {image_manifest} ({len(valid)} images)")
    print(f"Wrote {captions_path} ({len(valid) * args.captions_per_image} captions)")
    print(f"Wrote {pairs_path}")


if __name__ == "__main__":
    main()
