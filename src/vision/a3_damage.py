"""Read only the decode-failure list. Preserve byte-exact EXIF previews separately."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import subprocess

from PIL import Image

from .a3_delivery import unique


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def exif_preview(raw):
    """Extract the original IFD1 JPEG through EOI, without padding or re-encoding."""
    if raw[:4] != b"\xff\xd8\xff\xe1" or raw[6:12] != b"Exif\0\0":
        raise ValueError("Unsupported EXIF layout")
    tiff = raw[12:4 + int.from_bytes(raw[4:6], "big")]
    order = {b"II": "<", b"MM": ">"}.get(tiff[:2])
    if not order or struct.unpack_from(order+"H", tiff, 2)[0] != 42:
        raise ValueError("Malformed TIFF")

    def directory(offset):
        count = struct.unpack_from(order+"H", tiff, offset)[0]
        pos = offset + 2
        tags = {}
        for _ in range(count):
            tag, kind, n, value = struct.unpack_from(order+"HHII", tiff, pos)
            if tag in (513, 514):
                if tag in tags or kind != 4 or n != 1:
                    raise ValueError("Ambiguous preview offset")
                tags[tag] = value
            pos += 12
        return tags, struct.unpack_from(order+"I", tiff, pos)[0]

    _, pos = directory(struct.unpack_from(order+"I", tiff, 4)[0])
    if not pos:
        raise ValueError("No preview")
    tags, _ = directory(pos)
    start, length = tags[513], tags[514]
    if start + length > len(tiff):
        raise ValueError("Out-of-range preview")
    buf = tiff[start:start+length]
    if not buf.startswith(b"\xff\xd8") or b"\xff\xd9" not in buf:
        raise ValueError("Missing embedded JPEG")
    jpeg = buf[:buf.index(b"\xff\xd9")+2]
    with Image.open(BytesIO(jpeg)) as image:
        image.load()
        if image.format != "JPEG":
            raise ValueError("Invalid thumbnail type")
        return jpeg, list(image.size), 12+start


def decodes(raw):
    # Fail closed on decoder errors and warnings. No decoded pixels are written.
    result = subprocess.run(["ffmpeg", "-nostdin", "-v", "warning", "-xerror", "-err_detect",
                             "explode", "-f", "mjpeg", "-i", "pipe:0", "-frames:v", "1",
                             "-f", "null", "-"], input=raw, capture_output=True, timeout=30)
    if result.returncode or result.stderr.strip():
        return False
    try:
        with Image.open(BytesIO(raw)) as image:
            image.load()
            return image.format == "JPEG"
    except (ValueError, OSError):
        return False


def inspect(raw):
    preview, size, offset = exif_preview(raw)
    if not decodes(preview):
        raise ValueError("Preview failed strict decode")
    # Probe only existing main scan bytes after APP segments, never consume the thumbnail as a scan.
    table = raw.find(b"\xff\xdb\x00C\x00", 4 + int.from_bytes(raw[4:6], "big"))
    probe = decodes(raw[:2]+raw[table:]) if table >= 0 else None
    full = decodes(raw)
    return dict(bytes=len(raw), sha256=digest(raw), preview_sha256=digest(preview),
                preview_size=size, preview_offset=offset, preview_bytes=len(preview),
                main_table_offset=table if table >= 0 else None, main_decoded=full,
                scan_without_app_decoded=probe, use_for_predictions=False,
                disposition="needs_source_confirmation" if full or probe else "exclude"), preview


def recover_rows(helper, source, evidence, folder, name):
    """Preserve only decoder output before the first warning. Never certify a repair."""
    offset = evidence["main_table_offset"]
    if offset is None or evidence["disposition"] != "exclude":
        return
    result = subprocess.run([str(helper.resolve(strict=True))], input=source[:2]+source[offset:],
                            capture_output=True, timeout=30)
    if result.returncode != 2:
        raise ValueError("Unexpected strict decoder exit")
    header, _, data = result.stdout.partition(b"\n")
    if not data:
        return
    width, height = map(int, header.split())
    n, remainder = divmod(len(data), width*3)
    if remainder or not 0 < n < height <= 8192 or not 0 < width <= 8192:
        raise ValueError("Invalid partial rows")
    dest = folder/(name+"-partial.png")
    with dest.open("xb") as stream:
        Image.frombytes("RGB", (width, n), data).save(stream, format="PNG")
    with Image.open(dest) as image:
        if image.tobytes() != data:
            raise ValueError("RGB mismatch")
    return dict(width=width, rows=n, original_height=height, rgb_sha256=digest(data),
                png_sha256=digest(dest.read_bytes()), status="incomplete_unverified",
                first_warning=result.stderr.decode(errors="replace").strip(), use_for_predictions=False)


def run(issues, data, output, rows_helper=None):
    root = data.resolve(strict=True)
    failures = []
    for line in issues.read_bytes().splitlines():
        r = json.loads(line, object_pairs_hook=unique)
        if not r["issue"].startswith("解码失败"):
            continue
        name = r["week"]+"__"+r["fruit_id"]
        if not re.fullmatch(r"week_(0[1-9]|1[0-4])__(10|[1-9])_[1-9][0-9]*", name):
            raise ValueError("Invalid identity")
        p = root/r["path"]
        if (not p.is_relative_to(root/"附件1") or p.resolve() != p or p.stem != r["fruit_id"]
                or not p.parent.parent.name.startswith(r["week"]+"_")
                or p.parent.name != r["fruit_id"].split("_")[0].zfill(2)):
            raise ValueError("Wrong source path")
        failures.append((name, p, r))
    if not failures or len(set(x[0] for x in failures)) != len(failures):
        raise ValueError("Missing or duplicate failures")
    if output.resolve().is_relative_to((root/"附件1").resolve()):
        raise ValueError("Keep evidence separate from the dataset")
    records = []
    previews = {}
    for name, path, r in failures:
        evidence, previews[name] = inspect(path.read_bytes())
        records.append(dict(week=r["week"], fruit_id=r["fruit_id"], path=r["path"], **evidence))
    output.mkdir(parents=True, exist_ok=False)
    (output/"preview_only").mkdir()
    for key, raw in previews.items():
        with (output/"preview_only"/(key+".jpg")).open("xb") as stream:
            stream.write(raw)
    if rows_helper:
        for record, (name, path, _) in zip(records, failures):
            raw = path.read_bytes()
            if digest(raw) != record["sha256"]:
                raise ValueError("Changed source")
            record["partial"] = recover_rows(rows_helper, raw, record, output, name)
    evidence = dict(schema="a3-damage-v1", issues_sha256=digest(issues.read_bytes()),
                    source_files_modified=False, rows=records)
    with (output/"damage.json").open("xb") as stream:
        stream.write(json.dumps(evidence, ensure_ascii=False, indent=2).encode())
    return dict(inspected=len(records), previews=len(previews),
                excluded=sum(r["disposition"] == "exclude" for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--issues", "--data", "--output"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--rows-helper", type=Path, help="Local a3_rows executable")
    print(run(**vars(parser.parse_args())))
