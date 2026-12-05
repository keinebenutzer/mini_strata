#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

THRESHOLD=200
CONF=/etc/modprobe.d/nvidia-gsp.conf
OPTION='options nvidia NVreg_EnableGpuFirmware=0'
trap 'echo "Fehler in Zeile $LINENO. Vorgang abgebrochen." >&2' ERR

echo "Rechner: $(hostname)"
echo "Datum:   $(date '+%Y-%m-%d %H:%M:%S')"
echo

command -v nvidia-smi >/dev/null || { echo 'nvidia-smi fehlt.'; exit 1; }
if ! DATA=$(nvidia-smi --query-gpu=index,name,memory.total,memory.reserved,memory.used,memory.free --format=csv,noheader,nounits); then
    echo 'GPU-Speicherabfrage fehlgeschlagen. Keine Aenderung.'
    exit 1
fi
[[ -n "$DATA" ]] || { echo 'Keine NVIDIA-GPU gefunden.'; exit 1; }
LICENSE=$(modinfo -F license nvidia 2>/dev/null || true)
TOTAL_SUM=0 RESERVED_SUM=0 USED_SUM=0 FREE_SUM=0 COUNT=0 CANDIDATES=0 UNSAFE=0 ACTIVE=0

printf 'Kernelmodul: %s\n\n' "${LICENSE:-unbekannt}"
while IFS=',' read -r IDX NAME TOTAL RESERVED USED FREE; do
    IDX=$(xargs <<< "$IDX")
    NAME=$(xargs <<< "$NAME")
    TOTAL=$(xargs <<< "$TOTAL")
    RESERVED=$(xargs <<< "$RESERVED")
    USED=$(xargs <<< "$USED")
    FREE=$(xargs <<< "$FREE")
    for VALUE in "$IDX" "$TOTAL" "$RESERVED" "$USED" "$FREE"; do
        [[ "$VALUE" =~ ^[0-9]+$ ]] || { echo 'Ungueltige Speicherwerte. Keine Aenderung.'; exit 1; }
    done
    if ! DETAIL=$(nvidia-smi -i "$IDX" -q); then
        echo "GPU $IDX: Detailabfrage fehlgeschlagen. Keine Aenderung."
        exit 1
    fi
    GSP=$(awk -F ': ' '/GSP Firmware Version/ {print $2}' <<< "$DETAIL" | xargs)
    ARCH=$(awk -F ': ' '/Product Architecture/ {print $2}' <<< "$DETAIL" | xargs)
    PERCENT=$(awk -v r="$RESERVED" -v t="$TOTAL" 'BEGIN {if(t>0) printf "%.2f",100*r/t; else print "N/A"}')
    printf 'GPU %s: %s\n' "$IDX" "$NAME"
    printf '  Architektur:   %s\n' "${ARCH:-unbekannt}"
    printf '  Gesamt:        %s MiB\n  Reserviert:    %s MiB (%s %%)\n  Belegt:        %s MiB\n  Frei:          %s MiB\n  GSP:           %s\n' "$TOTAL" "$RESERVED" "$PERCENT" "$USED" "$FREE" "${GSP:-unbekannt}"
    # Konservative Freigabe nur fuer bekannte Ampere-/Turing-/Ada-GPUs.
    case "$ARCH" in
        Ampere|Turing|Ada|'Ada Lovelace') ;;
        *) UNSAFE=1; echo '  Architektur nicht automatisch freigegeben.' ;;
    esac
    if [[ "$GSP" == N/A ]]; then
        echo '  GSP bereits deaktiviert oder nicht verfuegbar.'
    elif [[ "$GSP" =~ ^[0-9]+(\.[0-9]+)+$ ]]; then
        ACTIVE=$((ACTIVE+1))
        if (( RESERVED >= THRESHOLD )); then
            CANDIDATES=$((CANDIDATES+1))
            echo '  Erhoehte Reserve bei aktivem GSP.'
        fi
    else
        UNSAFE=1
        echo '  GSP-Status unbekannt.'
    fi
    COUNT=$((COUNT+1))
    TOTAL_SUM=$((TOTAL_SUM+TOTAL))
    RESERVED_SUM=$((RESERVED_SUM+RESERVED))
    USED_SUM=$((USED_SUM+USED))
    FREE_SUM=$((FREE_SUM+FREE))
    echo
done <<< "$DATA"

printf 'Gesamtbilanz (%s GPUs)\n' "$COUNT"
printf '  Gesamt:        %s MiB\n  Reserviert:    %s MiB\n  Belegt:        %s MiB\n  Frei:          %s MiB\n' "$TOTAL_SUM" "$RESERVED_SUM" "$USED_SUM" "$FREE_SUM"
printf '  GPU-Kandidaten: %s (Schwelle: %s MiB je GPU)\n\n' "$CANDIDATES" "$THRESHOLD"

if (( ACTIVE == 0 )); then
    if (( UNSAFE )); then echo 'Status oder Architektur teilweise unbekannt. Keine Aenderung.'; else echo 'Kein aktives GSP erkannt. Keine Aenderung erforderlich.'; fi
    exit 0
fi
if [[ "$LICENSE" != NVIDIA ]] || (( UNSAFE )); then
    echo 'Kernelmodul oder GPU-Kompatibilitaet nicht freigegeben. Keine Aenderung.'
    exit 1
fi
if [[ -e "$CONF" || -L "$CONF" ]]; then
    if [[ -f "$CONF" && ! -L "$CONF" ]] && [[ $(cat "$CONF") == "$OPTION" ]]; then
        echo 'GSP-Deaktivierung bereits konfiguriert, aber noch nicht vollstaendig wirksam.'
        echo 'Initramfs-Status pruefen. Manueller Neustart zum geeigneten Zeitpunkt erforderlich.'
    else
        echo "Bestehende Datei $CONF nicht ueberschreiben. Manuell pruefen."
    fi
    exit 0
fi
if ! MODCONF=$(modprobe -c); then
    echo 'Modulkonfiguration nicht lesbar. Keine Aenderung.'
    exit 1
fi
if grep -Eq '^options[[:space:]]+nvidia[[:space:]].*NVreg_EnableGpuFirmware' <<< "$MODCONF" || grep -q 'NVreg_EnableGpuFirmware' /proc/cmdline; then
    echo 'Andere GSP-Einstellung vorhanden. Manuell pruefen.'
    exit 1
fi
if (( CANDIDATES == 0 )); then
    echo 'Keine GPU erreicht die eingestellte Schwelle. Keine Aenderung.'
    exit 0
fi
command -v update-initramfs >/dev/null || { echo 'update-initramfs fehlt. Keine Aenderung.'; exit 1; }
echo "Zielrechner: $(hostname)"
echo 'GSP soll systemweit fuer alle NVIDIA-GPUs deaktiviert werden.'
echo 'Die gesamte Reserve ist NICHT vollstaendig rueckgewinnbar.'
read -r -p 'Konfiguration aendern? [j/N]: ' ANSWER
if [[ ! "$ANSWER" =~ ^[jJyY]$ ]]; then
    echo 'Abgebrochen. Keine Aenderung.'
    exit 0
fi
# noclobber verhindert versehentliches Ueberschreiben einer vorhandenen Datei.
if ! sudo bash -c 'set -o noclobber; printf "%s\n" "$1" > "$2"' _ "$OPTION" "$CONF"; then
    echo 'Konfigurationsdatei konnte nicht sicher erstellt werden.'
    exit 1
fi
if ! sudo update-initramfs -u; then
    echo "Datei $CONF erstellt, aber Initramfs-Aktualisierung fehlgeschlagen."
    echo 'Vor einem manuellen Neustart den Fehler beheben.'
    exit 1
fi
echo
echo "GSP-Deaktivierung konfiguriert: $CONF"
echo 'Ein manueller Neustart ist erforderlich.'
echo 'Vorher Zielrechner, RAM-Disks, laufende Prozesse und Datenpersistenz pruefen.'
echo 'Es wurde KEIN Neustart ausgefuehrt.'
