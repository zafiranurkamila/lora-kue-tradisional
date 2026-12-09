import json

acuan = json.load(open("training/prompts_kandidat.json", encoding="utf-8"))
mine = json.load(open("eval/prompts.json", encoding="utf-8"))

print("Key acuan  :", sorted(acuan.keys()))
print("Key milikku:", sorted(mine.keys()))
assert set(acuan.keys()) == set(mine.keys()), "Key tidak sama dengan acuan!"

for k in ("steps", "guidance", "negative_prompt"):
    assert acuan[k] == mine[k], f"Nilai '{k}' berbeda: acuan={acuan[k]}, milikku={mine[k]}"

wajib = {"klepon", "serabi", "dadar gulung", "kue lapis"}
assert set(mine["kue"].keys()) == wajib, "Nama kue harus persis"

total = 0
for kue, daftar in mine["kue"].items():
    assert len(daftar) == 3, f"{kue}: harus 3 prompt"
    for p in daftar:
        assert p.startswith(f"a photo of {kue}"), f"Awalan salah: {p}"
        assert "colorful" not in p.lower(), f"Ada 'colorful': {p}"
        total += len(mine["seeds"])

print("OK. Total gambar per model:", total)