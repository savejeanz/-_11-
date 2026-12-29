"""Set the two repair overlay colors in a PCST config.yaml."""

import argparse
from datetime import datetime
from pathlib import Path
import re
import shutil


COLORS = {
    16: ("#B50137", "Repair inside GT"),
    17: ("#73C282", "Repair outside GT"),
}
PLACEHOLDERS = {14: "#999999", 15: "#AAAAAA"}


def configure(path, restore=False):
    if path.is_dir():
        path /= "config.yaml"
    path = path.resolve(strict=True)
    backup = path.with_name("config.willis-backup.yaml")
    if restore:
        shutil.copy2(backup, path)
        print(f"Restored {path} from {backup}")
        return
    text = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    match = re.search(r"(?m)^label:[ \t]*\r?$", text)
    if not match:
        raise ValueError("Could not find PCST label settings")
    start = match.end() + 1
    boundary = re.search(r"(?m)^[^\s#][^:\r\n]*:", text[start:])
    end = start + boundary.start() if boundary else len(text)
    label_body = text[start:end]
    original_body = label_body
    # PCST uses the number of label entries when filling missing IDs.
    for label, color in PLACEHOLDERS.items():
        if not re.search(rf"""(?m)^ {{2}}['"]?{label}['"]?:""", label_body):
            label_body = (
                newline.join((f"  '{label}':", f"    color: '{color}'", f"    name: Label {label}"))
                + newline + label_body
            )
    for label, (color, name) in COLORS.items():
        entry = newline.join((f"  '{label}':", f"    color: '{color}'", f"    name: {name}"))
        block = re.search(rf"""(?m)^ {{2}}['"]?{label}['"]?:[^\r\n]*(?:\r?\n {{4}}[^\r\n]*)*""", label_body)
        if block is None:
            label_body = entry + newline + label_body
            continue
        name_match = re.search(r"(?m)^ {4}name: *([^\r\n]+)", block.group(0))
        existing_name = name_match[1].strip().strip("'\"") if name_match else None
        if existing_name not in {f"Label {label}", name}:
            raise ValueError(f"Label {label} already has a custom name. Leave its settings in place.")
        label_body = label_body[:block.start()] + entry + label_body[block.end():]
    if label_body == original_body:
        print("The PCST repair colors are already configured.")
        return
    if backup.exists():
        backup = path.with_name(f"config.willis-{datetime.now():%Y%m%d-%H%M%S-%f}.yaml")
    shutil.copy2(path, backup)
    new_text = text[:start] + label_body + text[end:]
    temporary = path.with_name("config.willis-tmp.yaml")
    temporary.write_bytes(new_text.encode("utf-8"))
    temporary.replace(path)
    print(f"Updated {path}\nBackup: {backup}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="PCST.dist folder or its config.yaml")
    parser.add_argument("--restore", action="store_true", help="Restore the first backup")
    args = parser.parse_args()
    configure(args.config, args.restore)
