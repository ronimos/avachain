#!/bin/bash
# One cron tick of the ODM survey producer (src/avachain/survey_producer.py):
# poll S3 (download complete flights), start the next ready flight group
# (detached, one ODM job at a time under the NodeODM lock), clean up groups
# 7 days past the chain's DONE. Replaces the temporary poll loop that ran from
# a dev checkout (Ron, 2026-12-01).
#
# Cron runs it every [cron] poll_minutes under flock -n (install.py
# --survey-producer writes the line), so a tick still downloading makes the
# next one skip instead of piling up. A flight is picked up whenever it lands
# on S3: within one tick plus [poll] quiet_minutes of its last file.
#
# A failing step alerts once, when the producer goes from working to failing
# (a stamp file), not every 10 minutes; the first good tick after clears it.
set -uo pipefail
umask 002
# cron's PATH is /usr/bin:/bin; the aws CLI (and tools uas_pipeline calls) are
# in /usr/local/bin. The temporary loop ran from a login shell and had it.
export PATH="/usr/local/bin:/usr/bin:/bin${PATH:+:$PATH}"
DIR=$(cd "$(dirname "$0")" && pwd)
CFG=${1:-$DIR/slopes/survey_producer.toml}
PY=$DIR/.venv/bin/python
SP=("$PY" "$DIR/src/avachain/survey_producer.py" --config "$CFG")
STAMP=${AVACHAIN_PRODUCER_FAIL_STAMP:-$DIR/.survey_producer_failing}

echo "== $(date -Is) tick"
failed=""
for step in poll process cleanup; do
    "${SP[@]}" "$step" < /dev/null || failed="$failed $step(rc=$?)"
done

if [ -z "$failed" ]; then
    [ -e "$STAMP" ] && { rm -f "$STAMP"; echo "producer recovered"; }
    exit 0
fi
echo "FAILED:$failed"
if [ ! -e "$STAMP" ]; then
    date -Is > "$STAMP"
    # Alerts need a slope TOML (alerts.send reads its [alerts] section): the first slope's.
    TOML=$("$PY" -c 'import sys,tomllib,pathlib; c=pathlib.Path(sys.argv[1]); print(c.parent/tomllib.load(open(c,"rb"))["slopes"][0]/"slope_config.toml")' "$CFG") \
      && "$PY" "$DIR/src/avachain/alerts.py" --toml "$TOML" send \
           --subject "survey producer: cron tick failed:$failed" \
           --body "$(hostname) $(date -Is): $failed. Next alert only after a good tick. Log: the cron log of the survey producer." \
      || echo "alert not sent"
fi
exit 1
