"""Scoring and CSV workflows shared by the Streamlit dashboard pages."""

import csv
import re
from io import StringIO
from math import isfinite

import pandas as pd


BATCH_COLUMNS = (
    "age", "unit_price", "quantity", "purchase_frequency", "tenure_days",
    "days_since_last_purchase", "country", "gender", "preferred_category", "category",
)
INTEGER_FEATURES = {
    "age", "quantity", "purchase_frequency", "tenure_days", "days_since_last_purchase",
}
QUEUE_STATES = ("Baru", "Ditinjau", "Selesai")
PRIORITIES = ("Tinggi", "Rutin")
NOTE_LIMIT = 240
MAX_CSV_MB = 8
MAX_BATCH_ROWS = 2_000
MAX_QUEUE_ROWS = 5_000
MAX_QUEUE_ID = 999_999_999_999
QUEUE_COLUMNS = (
    "Profil", "Negara", "Kategori", "Skor", "Prediksi", "Prioritas", "Status", "Catatan",
)


def _read_csv(payload, required, optional, max_rows):
    if len(payload) > MAX_CSV_MB * 1024 * 1024:
        raise ValueError(f"Ukuran file CSV maksimal {MAX_CSV_MB} MB.")
    try:
        content = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Simpan file CSV dengan encoding UTF-8.") from error
    if "\0" in content:
        raise ValueError("File CSV berisi karakter yang tidak dapat dibaca.")
    reader = csv.reader(StringIO(content, newline=""), strict=True)
    try:
        header = [field.strip() for field in next(reader, [])]
        missing = [column for column in required if column not in header]
        unknown = [column for column in header if column not in (*required, *optional)]
        if missing:
            raise ValueError(f"Kolom wajib belum ada: {', '.join(missing)}.")
        if unknown or len(header) != len(set(header)):
            raise ValueError("Nama kolom CSV tidak sesuai templat atau ada yang berulang.")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Jumlah kolom pada baris {reader.line_num} tidak sesuai header.")
            rows.append(dict(zip(header, row)))
            if len(rows) > max_rows:
                raise ValueError(f"File CSV dapat memuat maksimal {max_rows} profil.")
    except csv.Error as error:
        raise ValueError("Format CSV tidak valid. Gunakan tanda koma sebagai pemisah.") from error
    if not rows:
        raise ValueError("File CSV belum berisi profil.")
    return rows


def _number(value, low, high, name, row_number, *, integer=False):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"Profil ke-{row_number}: {name} harus berupa angka.") from error
    if not isfinite(number) or not low <= number <= high:
        raise ValueError(f"Profil ke-{row_number}: {name} harus antara {low:g} dan {high:g}.")
    if integer:
        if not number.is_integer():
            raise ValueError(f"Profil ke-{row_number}: {name} harus berupa bilangan bulat.")
        return int(number)
    return number


def _category(value, choices, name, row_number):
    value = str(value).strip()
    if value not in choices:
        raise ValueError(f"Profil ke-{row_number}: {name} harus salah satu dari {', '.join(choices)}.")
    return value


def _label(score, threshold):
    return "Churn" if round(score, 12) >= threshold else "Tidak churn"


def _priority(prediction):
    return "Tinggi" if prediction == "Churn" else "Rutin"


def _write_csv(columns, rows):
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


def batch_template(artifact):
    """Return one synthetic example using the same defaults as the scoring form."""
    example = {}
    for name in BATCH_COLUMNS:
        if name in artifact["choices"]:
            example[name] = artifact["choices"][name][0]
        else:
            low, high = artifact["ranges"][name]
            value = (low + high) / 2
            example[name] = int(value) if name in INTEGER_FEATURES else round(value, 2)
    return _write_csv(BATCH_COLUMNS, [example])


def score_profiles(frame, artifact):
    """Validate raw form inputs and score all profiles in their original order."""
    if frame.columns.has_duplicates:
        raise ValueError("Nama kolom profil berulang.")
    missing = [feature for feature in BATCH_COLUMNS if feature not in frame.columns]
    if missing:
        raise ValueError(f"Kolom wajib belum ada: {', '.join(missing)}.")
    if frame.empty:
        raise ValueError("Belum ada profil untuk dihitung skornya.")
    profiles = []
    for row_number, values in enumerate(frame[list(BATCH_COLUMNS)].to_dict("records"), 1):
        profile = {}
        for name in BATCH_COLUMNS:
            if name in artifact["choices"]:
                profile[name] = _category(values[name], artifact["choices"][name], name, row_number)
            else:
                low, high = artifact["ranges"][name]
                profile[name] = _number(
                    values[name], low, high, name, row_number, integer=name in INTEGER_FEATURES,
                )
        profile["total_spend"] = profile["unit_price"] * profile["quantity"]
        profile["category_match"] = int(profile["category"] == profile["preferred_category"])
        profiles.append(profile)
    features = pd.DataFrame(profiles, columns=artifact["num"] + artifact["cat"])
    scores = artifact["model"].predict_proba(features)[:, 1]
    threshold = float(artifact["threshold"])
    return [
        {
            "Negara": profile["country"], "Kategori": profile["category"],
            "Skor": float(score), "Prediksi": _label(float(score), threshold),
        }
        for profile, score in zip(profiles, scores)
    ]


def score_batch(payload, artifact):
    rows = _read_csv(payload, BATCH_COLUMNS, (), MAX_BATCH_ROWS)
    return score_profiles(pd.DataFrame(rows), artifact)


def add_to_queue(entries, predictions):
    """Allocate stable IDs above existing IDs; caller extends the queue on success."""
    if len(entries) + len(predictions) > MAX_QUEUE_ROWS:
        raise ValueError(f"Antrean dapat memuat maksimal {MAX_QUEUE_ROWS} profil.")
    last_id = max((int(entry["Profil"].removeprefix("SIM-")) for entry in entries), default=0)
    if last_id + len(predictions) > MAX_QUEUE_ID:
        raise ValueError("Nomor profil terakhir sudah mencapai batas ID antrean.")
    return [
        {
            "Profil": f"SIM-{number:03}", **prediction,
            "Prioritas": _priority(prediction["Prediksi"]), "Status": QUEUE_STATES[0], "Catatan": "",
        }
        for number, prediction in enumerate(predictions, last_id + 1)
    ]


def prioritize_queue(entries):
    """Show open reviews first and highest scores first within each group."""
    return sorted(entries, key=lambda item: (item["Status"] == "Selesai", -item["Skor"]))


def _needs_spreadsheet_escape(note):
    return note.startswith(("'", "\t", "\r", "\n")) or note.lstrip().startswith(
        ("=", "+", "-", "@", "＝", "＋", "－", "＠", "\ufeff"),
    )


def queue_csv(entries):
    """Export a portable review list and keep user notes as spreadsheet text."""
    rows = []
    for entry in entries:
        note = entry.get("Catatan", "")
        rows.append({
            **entry, "Prioritas": _priority(entry["Prediksi"]),
            "Catatan": "'" + note if _needs_spreadsheet_escape(note) else note,
        })
    return _write_csv(QUEUE_COLUMNS, rows)


def load_queue(payload, artifact):
    """Validate a complete queue snapshot before replacing any session data."""
    required = tuple(column for column in QUEUE_COLUMNS if column not in ("Prioritas", "Catatan"))
    rows = _read_csv(payload, required, ("Prioritas", "Catatan"), MAX_QUEUE_ROWS)
    entries = []
    seen = set()
    for row_number, row in enumerate(rows, 1):
        profile = row["Profil"].strip()
        match = re.fullmatch(r"SIM-([0-9]{3,12})", profile)
        if not match or int(match[1]) == 0 or profile != f"SIM-{int(match[1]):03}":
            raise ValueError(f"Profil ke-{row_number}: gunakan ID seperti SIM-001.")
        if profile in seen:
            raise ValueError(f"Profil ke-{row_number}: ID {profile} muncul lebih dari sekali.")
        seen.add(profile)
        country = _category(row["Negara"], artifact["choices"]["country"], "Negara", row_number)
        category = _category(row["Kategori"], artifact["choices"]["category"], "Kategori", row_number)
        score = _number(row["Skor"], 0, 1, "Skor", row_number)
        label = _label(score, float(artifact["threshold"]))
        if row["Prediksi"].strip() != label:
            raise ValueError(f"Profil ke-{row_number}: Prediksi tidak sesuai dengan skor dan ambang model.")
        status = _category(row["Status"], QUEUE_STATES, "Status", row_number)
        note = row.get("Catatan", "")
        if note.startswith("'") and _needs_spreadsheet_escape(note[1:]):
            note = note[1:]
        if len(note) > NOTE_LIMIT:
            raise ValueError(f"Profil ke-{row_number}: Catatan maksimal {NOTE_LIMIT} karakter.")
        entries.append({
            "Profil": profile, "Negara": country, "Kategori": category, "Skor": score,
            "Prediksi": label, "Prioritas": _priority(label), "Status": status, "Catatan": note,
        })
    return entries
