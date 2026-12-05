#!/bin/sh
# ============================================================
# DUMMY/DEMO-Startskript fuer mini_strata (q36-Pfad)
# DEMO-Datei, bewusst NICHT ausfuehrbar abgelegt (chmod 644).
# Kopieren, Endungen/Config anpassen, dann chmod +x und starten.
# Die Variablen lassen sich auch direkt in die JSON eintragen;
# per export ist man beim Testen weniger anfaellig fuer Tippfehler.
# ============================================================

# ============================================================
# STRATA LOW-VRAM V2
# ============================================================

# Q8-Gewichtskopien deaktivieren (spart VRAM fuer die Gewichte)
#export STRATA_Q8_PACKED=0

# Low-VRAM-Modus aktivieren (96 MiB Attention-Puffer)
#export STRATA_Q36_LOW_VRAM=1

# Sicherheitsreserve in MiB (Standard: 96)
# Testwerte: 96, 64, 48, 32, 16, 0
#export STRATA_Q36_HEADROOM_MIB=16

# ============================================================
# STRATA LOW-VRAM V3
# ============================================================

# GEMM-Attention-Puffergroesse in MiB
# Testwerte: 96, 72, 48, 32, 24, 16
#export STRATA_Q36_ATT_SCORE_MIB=24

# Split-K-Attention: gleichzeitig verarbeitete Query-Token
# Testwerte: 64, 32, 16, 8, 4, 2, 1
#export STRATA_Q36_SPLIT_ATT_ROWS=8

# Split-K-Attention auch fuer Prefill verwenden
# Verzicht auf GEMM-Attention- und FP16-KV-Arbeitspuffer
# Experimentell, moegliche Prefill-Leistungseinbussen
#export STRATA_Q36_SPLIT_PREFILL_ATT=1

# ============================================================
# DIAGNOSE UND TELEMETRIE
# ============================================================

# Expertenplatzierung protokollieren
#export STRATA_Q36_PLACE_DEBUG=1

# Erweiterte VRAM-Telemetrie (V3)
#export STRATA_Q36_VRAM_TRACE=1

# ============================================================
# WEITERE BESTEHENDE STRATA-OPTIONEN
# ============================================================

# MMQ-Kernel deaktivieren
#export STRATA_Q36_NO_MMQ=1

# Experten-Staging-Puffer erzwingen
# Verhindert automatischen Fallback auf CPU-Pool
# Auf 4 GB VRAM vorerst nicht empfohlen
#export STRATA_Q36_KEEP_STAGING=1

# ============================================================
# BEWUSKT AKTIVE TESTKOMBINATION (vom Nutzer auf 4-GB-Karte getestet)
# ============================================================

# V2 Low-VRAM
export STRATA_Q8_PACKED=0
export STRATA_Q36_LOW_VRAM=1
export STRATA_Q36_HEADROOM_MIB=16
export STRATA_Q36_PLACE_DEBUG=1

# V3 Low-VRAM
export STRATA_Q36_SPLIT_ATT_ROWS=8
export STRATA_Q36_VRAM_TRACE=1

# Weitere V3-Optimierungen (kommentiert lassen, bis kalibriert)
#export STRATA_Q36_ATT_SCORE_MIB=24
#export STRATA_Q36_SPLIT_PREFILL_ATT=1

# ============================================================
# START (Pfade relativ zum Ort dieses Skripts)
# ============================================================

HERE="$(cd "$(dirname "$0")" && pwd)"

exec "$HERE/.venv/bin/python" "$HERE/serve/server.py" \
  --engine strata \
  --config "$HERE/strata-qwen36-dflash.json" \
  --port 11435 \
  --host 0.0.0.0 \
  --no-api-key \
  --open
