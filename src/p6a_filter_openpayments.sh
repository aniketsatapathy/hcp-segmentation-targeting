#!/usr/bin/env bash
# =============================================================================
# PHASE 6a - STAGE-1 STREAMING FILTER FOR CMS OPEN PAYMENTS
# =============================================================================
# Problem: OP_DTL_GNRL_PGYR2024 is 8.4 GB / 15.6 M rows. The analysis box has
# 3 GB of RAM. Both `pd.read_csv` and a DuckDB scan get OOM-killed (DuckDB
# exits silently, leaving a 0-byte output file - which is worse than crashing,
# because the pipeline appears to succeed).
#
# Solution: never hold the file in memory. `dd` reads fixed byte ranges and
# pipes them through `grep`, so resident memory is a few MB regardless of file
# size. This is the classic "filter wide and cheap, verify narrow and exact"
# pattern - grep is a coarse WHOLE-LINE match and will catch a brand name that
# appears in a free-text context field, so p6_openpayments.py re-checks every
# surviving row against the five real product-name columns.
#
# Result: 8.4 GB -> 640 MB, 15.6 M rows -> 1,142,493 rows, in ~55 seconds.
#
# Note on chunking: 2200 MB x 4 covers the 8554 MB file. Byte ranges cut
# mid-line at each boundary, producing up to 3 malformed rows out of 1.1 M.
# The Python stage drops rows whose field count != 91 rather than guessing.
# (Measured: 0 malformed rows survived to the parser, because the partial lines
# did not match the drug pattern.)
# =============================================================================
set -euo pipefail

OP="${1:?usage: $0 /path/to/OP_DTL_GNRL_PGYR2024_*.csv}"
OUT="${2:-data/op_diab.csv}"

# Diabetes portfolio: brands + molecules, matching the therapeutic scope used
# in Phase 1 so both datasets describe the same market.
PAT='ozempic|rybelsus|wegovy|trulicity|victoza|mounjaro|zepbound|jardiance|farxiga|invokana|januvia|janumet|tradjenta|synjardy|xigduo|glyxambi|lantus|basaglar|toujeo|tresiba|humalog|novolog|lyumjev|fiasp|levemir|soliqua|byetta|bydureon|steglatro|semaglutide|tirzepatide|dulaglutide|liraglutide|empagliflozin|dapagliflozin|sitagliptin|linagliptin|insulin|metformin'

SIZE_MB=$(( $(stat -c%s "$OP") / 1048576 ))
CHUNK=2200
echo "source : $OP  (${SIZE_MB} MB)"
echo "output : $OUT"

: > "$OUT"
for (( skip=0; skip<SIZE_MB; skip+=CHUNK )); do
  dd if="$OP" bs=1M skip="$skip" count="$CHUNK" 2>/dev/null \
    | LC_ALL=C grep -i -E "$PAT" >> "$OUT" || true
  echo "  chunk @${skip}MB done -> $(du -h "$OUT" | cut -f1)"
done

echo "rows: $(wc -l < "$OUT")"
echo "Next: python src/p6_openpayments.py $OUT"
